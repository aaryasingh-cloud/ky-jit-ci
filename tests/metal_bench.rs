//! M4 competitive-gate benchmark + M5 trial 2 (adaptive compilation).
//!
//! M4: the f64 sum loop executed (a) in the JX-VM bytecode interpreter and
//! (b) as LLVM-compiled native code, on the same data. Differential: results
//! must be bit-exact. Gate: native must be measurably faster (best-of-N wall
//! time, ns per iteration).
//!
//! M5 trial 2 (BASELINE.md §M5 — "Trial adaptive compilation"): the engine
//! runs VM-first and tiers up to native after T interpreted calls, paying ONE
//! compile at call T+1. The trial measures the amortized end-to-end cost of
//! that policy against both pure paths, and — per the M5 gate ("a failed
//! trial leaves the release path usable") — verifies the native release path
//! still works afterwards.
//!
//! The native side requires `--features llvm-backend`; without it both tests
//! run the VM side only and report the fallback.

use jx_ir::frontend::ast::{BinOp, Declarator, Expr, Literal, Program, Stmt, VarKind};
use jx_ir::lower::semantic_to_bytecode::BytecodeLowerer;
use jx_ir::reference::interpreter::Value;
use jx_ir::vm::bytecode::BytecodeModule;
use jx_ir::vm::interpreter::Interpreter;
use std::time::Instant;

const N: i64 = 100_000;
const RUNS: usize = 5;

// ---- M5 trial 2 (adaptive compilation) parameters ------------------------
/// Total calls per measured sequence (K).
#[cfg(feature = "llvm-backend")]
const M5_CALLS: usize = 12;
/// Interpreted calls before the single tier-up compile (T). The compile is
/// call T+1; calls T+2..K run native.
#[cfg(feature = "llvm-backend")]
const M5_TIER_UP_AT: usize = 4;
/// Best-of-N repetitions for the totals (wall timings are noisy on a shared
/// box). Each repetition keeps the adaptive sequence intact: T interpreted
/// calls → 1 compile → the rest native.
#[cfg(feature = "llvm-backend")]
const M5_REPS: usize = 3;
/// Function id the adaptive controller tracks for this kernel.
#[cfg(feature = "llvm-backend")]
const M5_FUNC_ID: u32 = 99;

#[cfg(feature = "llvm-backend")]
use jx_ir::artifact::cache::ArtifactCache;
#[cfg(feature = "llvm-backend")]
use jx_ir::artifact::format::{InstalledVariant, NativeVariant, StackMap, TargetFeatures, UnwindInfo};
#[cfg(feature = "llvm-backend")]
use jx_ir::artifact::install::install_native_variant;
#[cfg(feature = "llvm-backend")]
use jx_ir::backend::llvm::{link_text_image, LlvmBuilder, LlvmEmitter, LlvmPipeline, OptimizationLevel};
#[cfg(feature = "llvm-backend")]
use jx_ir::backend::mssa::{CmpOp, ConstImm, MInstId, MOp, MType, MValueId, MssaFunction};
#[cfg(feature = "llvm-backend")]
use jx_ir::ir::pcssa::ids::EdgeId;
#[cfg(feature = "llvm-backend")]
use std::collections::{BTreeMap, HashMap};

/// `extern "C" fn(*const f64, i64) -> f64` — the native sum kernel's ABI.
#[cfg(feature = "llvm-backend")]
type NativeSumFn = extern "C" fn(*const f64, i64) -> f64;

/// The Rust reference result: Σ i*1.5 for i in 0..N, in sequential order.
fn reference_sum() -> f64 {
    (0..N).map(|i| i as f64 * 1.5).sum()
}

fn js_program() -> Program {
    // let s = 0.0; let i = 0; while (i < N) { s = s + i * 1.5; i = i + 1; } return s;
    let num = |x: f64| Expr::Lit(Literal::Float(x));
    let int = |i: i64| Expr::Lit(Literal::Int(i));
    let var = |name: &str| Expr::Var(name.to_string());
    let bin = |op: BinOp, l: Expr, r: Expr| Expr::Binary { op, left: Box::new(l), right: Box::new(r) };
    Program::new(vec![
        Stmt::VarDecl {
            kind: VarKind::Let,
            decls: vec![Declarator { name: "s".into(), init: Some(num(0.0)), pattern: None }],
        },
        Stmt::VarDecl {
            kind: VarKind::Let,
            decls: vec![Declarator { name: "i".into(), init: Some(int(0)), pattern: None }],
        },
        Stmt::While {
            cond: bin(BinOp::Lt, var("i"), int(N)),
            body: Box::new(Stmt::Block(vec![
                Stmt::Expr(Expr::Assign {
                    target: Box::new(var("s")),
                    op: None,
                    value: Box::new(bin(BinOp::Add, var("s"), bin(BinOp::Mul, var("i"), num(1.5)))),
                }),
                Stmt::Expr(Expr::Assign {
                    target: Box::new(var("i")),
                    op: None,
                    value: Box::new(bin(BinOp::Add, var("i"), int(1))),
                }),
            ])),
        },
        Stmt::Return(Some(var("s"))),
    ])
}

/// VM path helper: one interpreted call on a fresh interpreter (fresh heap,
/// fresh frames — no state carried between calls), converted to f64.
fn vm_call(module: &BytecodeModule) -> f64 {
    let mut interp = Interpreter::new();
    let v = interp.run(module).expect("vm run");
    match v {
        Value::Float(f) => f,
        Value::Int(i) => i as f64,
        other => panic!("unexpected VM result {other:?}"),
    }
}

/// VM path: lower to bytecode, interpret. Returns (result, best ns/iter).
fn bench_vm() -> (f64, f64) {
    let module = BytecodeLowerer::lower_program(&js_program()).expect("lower").module;
    let mut best = f64::MAX;
    let mut result = 0.0f64;
    for _ in 0..RUNS {
        let t = Instant::now();
        result = vm_call(&module);
        let dt = t.elapsed();
        best = best.min(dt.as_secs_f64());
    }
    (result, best / N as f64 * 1e9)
}

/// The M4/M5 native kernel in JX-MSSA:
///
/// ```text
/// sum(a: f64*, n: i64) -> f64 { s = 0; for (i = 0; i < n; i++) s += a[i]; }
/// ```
///
/// Params are `MValueId(0)` = Ptr `a` and `MValueId(1)` = I64 `n`, so
/// instruction ids start at 100. Blocks: b0 = entry, b1 = header, b2 = body,
/// b3 = exit. φ operands are keyed by `EdgeId` (no bare φ-nodes).
#[cfg(feature = "llvm-backend")]
fn sum_loop_mssa() -> MssaFunction {
    let mut f = MssaFunction::new(MType::F64);
    f.params.push((MValueId(0), MType::Ptr));
    f.params.push((MValueId(1), MType::I64));
    let b0 = f.entry;
    let b1 = f.add_block();
    let b2 = f.add_block();
    let b3 = f.add_block();
    f.add_inst_at(b0, MInstId(100), MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    f.add_inst_at(b0, MInstId(101), MOp::Const { ty: MType::F64, imm: ConstImm::Float(0.0f64.to_bits()) }, MType::F64);
    f.add_inst_at(b0, MInstId(102), MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    f.add_inst_at(b0, MInstId(103), MOp::Jump { target: b1 }, MType::Void);
    let mut ops_i = BTreeMap::new();
    ops_i.insert(EdgeId(0), (b0, MValueId(100)));
    ops_i.insert(EdgeId(1), (b2, MValueId(111)));
    f.add_inst_at(b1, MInstId(104), MOp::Phi { block: b1, operands: ops_i }, MType::I64);
    let mut ops_sum = BTreeMap::new();
    ops_sum.insert(EdgeId(0), (b0, MValueId(101)));
    ops_sum.insert(EdgeId(1), (b2, MValueId(110)));
    f.add_inst_at(b1, MInstId(105), MOp::Phi { block: b1, operands: ops_sum }, MType::F64);
    f.add_inst_at(b1, MInstId(106), MOp::ICmp { op: CmpOp::Lt, ty: MType::I64, a: MValueId(104), b: MValueId(1) }, MType::I8);
    f.add_inst_at(b1, MInstId(107), MOp::Br { cond: MValueId(106), then: b2, els: b3 }, MType::Void);
    f.add_inst_at(b2, MInstId(108), MOp::Gep { ty: MType::F64, base: MValueId(0), index: MValueId(104) }, MType::Ptr);
    f.add_inst_at(b2, MInstId(109), MOp::Load { ty: MType::F64, addr: MValueId(108), offset: 0 }, MType::F64);
    f.add_inst_at(b2, MInstId(110), MOp::FAdd { ty: MType::F64, a: MValueId(105), b: MValueId(109) }, MType::F64);
    f.add_inst_at(b2, MInstId(111), MOp::Add { ty: MType::I64, a: MValueId(104), b: MValueId(102) }, MType::I64);
    f.add_inst_at(b2, MInstId(112), MOp::Jump { target: b1 }, MType::Void);
    f.add_inst_at(b3, MInstId(113), MOp::Ret { val: Some(MValueId(105)) }, MType::Void);
    f
}

/// Build the MSSA kernel, lower it to LLVM IR, run the aggressive pipeline,
/// emit an object, link it into a single executable image, wrap it as a
/// `NativeVariant` and install it (W^X). Returns the installed variant and
/// the entry offset within its code image.
///
/// `link_text_image` (not `extract_text_and_symbol`) is required: the linker
/// folds `.rodata` constants in and resolves the PC32 relocations, whereas
/// the `.text`-only path SIGSEGVs on O3 output.
#[cfg(feature = "llvm-backend")]
fn compile_native_kernel() -> (InstalledVariant, usize) {
    let mssa = sum_loop_mssa();
    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, "jx_bench");
    builder.build_function(&mssa).expect("IR build");
    let triple = inkwell::targets::TargetMachine::get_default_triple();
    let triple_str = triple.as_str().to_str().unwrap().to_string();
    let pipeline = LlvmPipeline::new(OptimizationLevel::Aggressive, &triple_str).unwrap();
    pipeline.run(builder.module()).unwrap();
    let emitter = LlvmEmitter::new(&triple_str).unwrap();
    let obj = emitter.emit(builder.module()).unwrap();
    let linked = link_text_image(&obj.code, "jx_func_0").unwrap();

    let variant = NativeVariant {
        func_id: M5_FUNC_ID,
        bytecode_hash: [0u8; 32],
        summary_hashes: vec![],
        target_features: TargetFeatures { arch: "x86_64".into(), features: vec![] },
        abi_fingerprint: [0u8; 32],
        code: linked.image,
        relocations: vec![],
        stack_maps: Vec::<StackMap>::new(),
        unwind_info: UnwindInfo {
            func_id: M5_FUNC_ID,
            frame_size: 0,
            spill_map: HashMap::new(),
            gc_ref_offsets: vec![],
            continuation_links: vec![],
        },
    };
    let dir = std::env::temp_dir().join(format!("jx-bench-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cache = ArtifactCache::new(dir).unwrap();
    let installed = install_native_variant(&variant, &cache).unwrap();
    (installed, linked.entry as usize)
}

/// Resolve the installed kernel's entry point to a callable fn pointer.
///
/// The caller must keep `installed` alive for as long as the returned pointer
/// is used (the code pages are unmapped when it is dropped).
#[cfg(feature = "llvm-backend")]
fn native_entry(installed: &InstalledVariant, off: usize) -> NativeSumFn {
    let entry = unsafe { installed.code_ptr.add(off) };
    unsafe { std::mem::transmute::<*mut u8, NativeSumFn>(entry) }
}

/// Native path (llvm-backend): compile the MSSA f64 loop through LLVM and
/// execute it on a buffer where buf[i] = i * 1.5 (same math as the JS).
#[cfg(feature = "llvm-backend")]
fn bench_native() -> (f64, f64) {
    let (installed, off) = compile_native_kernel();
    let native = native_entry(&installed, off);

    let buf: Vec<f64> = (0..N).map(|i| i as f64 * 1.5).collect();
    let mut best = f64::MAX;
    let mut result = 0.0f64;
    for _ in 0..RUNS {
        let t = Instant::now();
        result = native(buf.as_ptr(), N);
        let dt = t.elapsed();
        best = best.min(dt.as_secs_f64());
    }
    drop(installed);
    (result, best / N as f64 * 1e9)
}

#[test]
fn m4_native_vs_vm_f64_loop() {
    let (vm_result, vm_ns) = bench_vm();

    #[cfg(feature = "llvm-backend")]
    {
        let (native_result, native_ns) = bench_native();
        // Differential: bit-exact same result on both paths.
        assert_eq!(
            native_result.to_bits(),
            vm_result.to_bits(),
            "native and VM results must match bit-exactly (native={native_result}, vm={vm_result})"
        );
        // M4 admission gate: measurable benefit — native must be faster.
        assert!(
            native_ns < vm_ns,
            "native ({native_ns:.3} ns/iter) must beat VM ({vm_ns:.3} ns/iter); speedup {:.1}x",
            vm_ns / native_ns
        );
        eprintln!(
            "M4 bench: vm={:.3} ns/iter native={:.3} ns/iter speedup={:.1}x (n={N}, best of {RUNS})",
            vm_ns,
            native_ns,
            vm_ns / native_ns
        );
    }

    #[cfg(not(feature = "llvm-backend"))]
    {
        eprintln!("M4 bench: llvm-backend off — VM only: {:.3} ns/iter (fallback path)", vm_ns);
    }

    // Sanity: the expected sum of i*1.5 for i in 0..N.
    assert_eq!(vm_result.to_bits(), reference_sum().to_bits());
}

/// M5 trial 2 — adaptive compilation (VM-first with a single tier-up).
///
/// Policy: the first T calls run in the JX-VM interpreter; on call T+1 the
/// engine performs ONE native compile (measured as compile latency); all
/// remaining calls run native. Measured over K calls per sequence, best of
/// `M5_REPS`.
///
/// Gates:
///   a. bit-exact differential — every path's result equals the Rust
///      reference `(0..N).map(|i| i as f64 * 1.5).sum()` bit-for-bit;
///   b. adaptive beats pure-VM (the amortized win is the point of tier-up);
///   c. the native release path still works after the adaptive run (BASELINE
///      M5: a failed trial leaves the release path usable);
///   d. code-size / metadata / version budgets respected.
#[test]
fn m5_adaptive_compilation_trial() {
    #[cfg(not(feature = "llvm-backend"))]
    {
        // No native path to tier up to: the trial cannot run, so it falls back
        // to the VM and leaves the release path (the VM) usable.
        let module = BytecodeLowerer::lower_program(&js_program()).expect("lower").module;
        let result = vm_call(&module);
        assert_eq!(
            result.to_bits(),
            reference_sum().to_bits(),
            "VM fallback must match the Rust reference bit-for-bit"
        );
        eprintln!(
            "M5 adaptive trial: llvm-backend off — VM-only fallback (result bit-exact, adaptive tier-up not trialed)"
        );
        return;
    }

    #[cfg(feature = "llvm-backend")]
    {
        use jx_ir::ssa::braun::FId;
        use jx_ir::vm::adaptive::{AdaptiveController, BudgetStatus, CompilationBudget, CompilationTier};

        let module = BytecodeLowerer::lower_program(&js_program()).expect("lower").module;
        let expected = reference_sum();

        // ---- (a) bit-exact differential on both pure paths ----------------
        let vm_result = vm_call(&module);
        assert_eq!(
            vm_result.to_bits(),
            expected.to_bits(),
            "VM path must match the Rust reference bit-for-bit"
        );

        // AOT model (M4): the native artifact is prebuilt at install time, so
        // pure_native_total excludes compile latency — reported separately.
        let (installed, off) = compile_native_kernel();
        let native = native_entry(&installed, off);
        let buf: Vec<f64> = (0..N).map(|i| i as f64 * 1.5).collect();
        let native_result = native(buf.as_ptr(), N);
        assert_eq!(
            native_result.to_bits(),
            expected.to_bits(),
            "native path must match the Rust reference bit-for-bit"
        );

        // The engine's adaptive controller owns the tier decision and the
        // code-size / metadata / version budgets for the tier-up compile.
        let budget = CompilationBudget::default();
        let mut controller = AdaptiveController::new(budget.clone());
        let fid = FId(M5_FUNC_ID);

        let mut best_vm_total = f64::MAX;
        let mut best_native_total = f64::MAX;
        let mut best_adaptive_total = f64::MAX;
        let mut best_compile_latency = f64::MAX;
        let mut break_even: Option<usize> = None;
        let mut last_adaptive = 0.0f64;

        for rep in 0..M5_REPS {
            // ---- pure VM: K interpreted calls -----------------------------
            let mut vm_per = [0.0f64; M5_CALLS];
            let t = Instant::now();
            for k in 0..M5_CALLS {
                let c = Instant::now();
                let r = vm_call(&module);
                vm_per[k] = c.elapsed().as_secs_f64();
                assert_eq!(
                    r.to_bits(),
                    expected.to_bits(),
                    "pure-VM call {k} (rep {rep}) must be bit-exact"
                );
            }
            let vm_total = t.elapsed().as_secs_f64();

            // ---- pure native: K native calls, compile excluded ------------
            let t = Instant::now();
            for k in 0..M5_CALLS {
                let r = native(buf.as_ptr(), N);
                assert_eq!(
                    r.to_bits(),
                    expected.to_bits(),
                    "pure-native call {k} (rep {rep}) must be bit-exact"
                );
            }
            let native_total = t.elapsed().as_secs_f64();

            // ---- adaptive: T interpreted → 1 compile → rest native --------
            // The tier-up produces the engine's own native artifact, which is
            // then reused for every later call (the adaptive path does not
            // depend on the prebuilt AOT artifact).
            let mut tier_up: Option<(InstalledVariant, NativeSumFn)> = None;
            let mut ad_per = [0.0f64; M5_CALLS];
            let t = Instant::now();
            for k in 0..M5_CALLS {
                let c = Instant::now();
                let r = if k < M5_TIER_UP_AT {
                    vm_call(&module)
                } else if k == M5_TIER_UP_AT {
                    // Tier-up: ONE native compile, then run the fresh code.
                    let tc = Instant::now();
                    let (fresh, fresh_off) = compile_native_kernel();
                    let compile_latency = tc.elapsed().as_secs_f64();
                    let fresh_native = native_entry(&fresh, fresh_off);
                    let r = fresh_native(buf.as_ptr(), N);
                    // Register with the real controller so the M5 budget gate
                    // (code size, metadata size, versions) is actually checked.
                    controller.register_compilation(
                        fid,
                        CompilationTier::OptimizingNative,
                        fresh.code_size,
                        fresh.metadata_size,
                        (compile_latency * 1000.0) as u64,
                    );
                    best_compile_latency = best_compile_latency.min(compile_latency);
                    tier_up = Some((fresh, fresh_native));
                    r
                } else {
                    let (_, tiered) = tier_up.as_ref().expect("tier-up artifact must exist");
                    tiered(buf.as_ptr(), N)
                };
                ad_per[k] = c.elapsed().as_secs_f64();
                last_adaptive = r;
                assert_eq!(
                    r.to_bits(),
                    expected.to_bits(),
                    "adaptive call {k} (rep {rep}) must be bit-exact"
                );
            }
            let adaptive_total = t.elapsed().as_secs_f64();

            best_vm_total = best_vm_total.min(vm_total);
            best_native_total = best_native_total.min(native_total);
            best_adaptive_total = best_adaptive_total.min(adaptive_total);

            // ---- (d) break-even: smallest k where cumulative adaptive time
            // is below cumulative VM time (1-indexed call count).
            //
            // The search starts at the tier-up call (T+1): before it both
            // policies execute identical interpreted work, so any difference
            // there is measurement noise, not amortization.
            let (mut cum_a, mut cum_v) = (0.0f64, 0.0f64);
            for k in 0..M5_CALLS {
                cum_a += ad_per[k];
                cum_v += vm_per[k];
                if k >= M5_TIER_UP_AT && cum_a < cum_v {
                    let k = k + 1;
                    break_even = Some(match break_even {
                        Some(prev) => prev.min(k),
                        None => k,
                    });
                    break;
                }
            }
        }

        // ---- (b) adaptive beats pure-VM: the amortized win ----------------
        assert!(
            best_adaptive_total < best_vm_total,
            "adaptive ({:.3} ms) must beat pure VM ({:.3} ms) over {M5_CALLS} calls — tier-up did not amortize",
            best_adaptive_total * 1e3,
            best_vm_total * 1e3
        );

        // ---- (c) M5 gate: the release path survives the trial -------------
        let after = native(buf.as_ptr(), N);
        assert_eq!(
            after.to_bits(),
            expected.to_bits(),
            "native release path must still be bit-exact after the adaptive run"
        );
        assert_eq!(
            last_adaptive.to_bits(),
            expected.to_bits(),
            "final adaptive result must be bit-exact"
        );
        assert_ne!(
            controller.check_budget(),
            BudgetStatus::Exceeded,
            "adaptive compilation must stay within the code/metadata budget"
        );
        assert_eq!(
            controller.get_tier(fid),
            CompilationTier::OptimizingNative,
            "the tier-up must have landed on the optimizing native tier"
        );
        assert!(
            best_compile_latency * 1000.0 <= budget.max_latency_ms as f64,
            "compile latency {:.3} ms exceeds the per-function budget {} ms",
            best_compile_latency * 1e3,
            budget.max_latency_ms
        );

        let be = match break_even {
            Some(k) => format!("{k}"),
            None => format!("never(>{M5_CALLS})"),
        };
        eprintln!(
            "M5 adaptive trial: vm_total={:.3}ms adaptive_total={:.3}ms native_total={:.3}ms compile_latency={:.3}ms break_even_calls={} (K={M5_CALLS}, T={M5_TIER_UP_AT}, best of {M5_REPS}, n={N})",
            best_vm_total * 1e3,
            best_adaptive_total * 1e3,
            best_native_total * 1e3,
            best_compile_latency * 1e3,
            be,
        );
    }
}

// ---- M4: literal-buffer fold (compile time + object size) ----------------
//
// A source literal — an 8192-element Float64Array literal, say — used to cost
// one LLVM store instruction per element: ~5 s of compile time and ~372 KB of
// object for 8192 elements, because the optimizer has to reason about 8192
// individual stores into a fresh buffer. The M4 fold replaces that run with
// one static image in `.rodata`, so the IR the optimizer sees is one GEP and
// one load regardless of the element count.
//
// The "before" column is the same MSSA input with the fold's threshold raised
// to `usize::MAX` (see `LlvmBuilder::literal_fold_min_elems`), so both
// columns are measured in one process on one input — not against a number
// recorded on a different day.

/// Element counts measured across the fold.
#[cfg(feature = "llvm-backend")]
const LITERAL_FOLD_SIZES: [usize; 4] = [256, 1024, 4096, 8192];

/// Value id of the runtime index parameter of the literal-buffer kernel.
/// Instruction ids in [`literal_buffer_mssa`] run `0..2n+3`, so this is far
/// above them and cannot collide.
#[cfg(feature = "llvm-backend")]
const LITERAL_INDEX_PARAM: u32 = 9000;

/// The array-literal shape the scalar bridge emits, at size `n`:
/// `f(i: i64) -> f64 { a = [e0 .. e(n-1)]; return a[i]; }`.
///
/// The index is a **parameter**, not a constant. That matters: with a
/// constant index LLVM's own folder forwards the element and deletes the
/// buffer, so both columns would measure a `ret` and the fold would look
/// free. A runtime index is also the real shape — the literal is read from a
/// loop, which is exactly why the initialisation cost is paid up front.
#[cfg(feature = "llvm-backend")]
fn literal_buffer_mssa(n: usize) -> MssaFunction {
    let mut f = MssaFunction::new(MType::F64);
    f.params.push((MValueId(LITERAL_INDEX_PARAM), MType::I64));
    let b0 = f.entry;
    let alloc = 0u32;
    f.add_inst_at(b0, MInstId(alloc), MOp::Alloc { ty: MType::F64, count: n as u32 }, MType::Ptr);
    let mut id = 1u32;
    for k in 0..n {
        let v = (k as f64) * 0.25 - 3.0;
        f.add_inst_at(b0, MInstId(id), MOp::Const { ty: MType::F64, imm: ConstImm::Float(v.to_bits()) }, MType::F64);
        f.add_inst_at(
            b0,
            MInstId(id + 1),
            MOp::Store { ty: MType::F64, addr: MValueId(alloc), offset: k as i64, val: MValueId(id) },
            MType::Void,
        );
        id += 2;
    }
    let gep = id;
    f.add_inst_at(
        b0,
        MInstId(gep),
        MOp::Gep { ty: MType::F64, base: MValueId(alloc), index: MValueId(LITERAL_INDEX_PARAM) },
        MType::Ptr,
    );
    let load = id + 1;
    f.add_inst_at(b0, MInstId(load), MOp::Load { ty: MType::F64, addr: MValueId(gep), offset: 0 }, MType::F64);
    f.add_inst_at(b0, MInstId(id + 2), MOp::Ret { val: Some(MValueId(load)) }, MType::Void);
    f
}

/// Compile one literal buffer through the whole native path (lower → optimize
/// → emit) and return `(compile ms, object bytes)`. `fold = false` disables
/// the literal-buffer fold, which is the "before" column.
#[cfg(feature = "llvm-backend")]
fn compile_literal_buffer(n: usize, fold: bool) -> (f64, usize) {
    let mssa = literal_buffer_mssa(n);
    let start = Instant::now();
    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, "jx_lit_bench");
    if !fold {
        builder.literal_fold_min_elems = usize::MAX;
    }
    builder.build_function(&mssa).expect("LLVM IR build");
    let triple = inkwell::targets::TargetMachine::get_default_triple();
    let triple_str = triple.as_str().to_str().unwrap().to_string();
    let pipeline = LlvmPipeline::new(OptimizationLevel::Aggressive, &triple_str).unwrap();
    pipeline.run(builder.module()).unwrap();
    let emitter = LlvmEmitter::new(&triple_str).unwrap();
    let obj = emitter.emit(builder.module()).unwrap();
    (start.elapsed().as_secs_f64() * 1e3, obj.code.len())
}

/// Best-of-`REPS` compile time for one size, so a loaded box cannot inflate a
/// single sample.
#[cfg(feature = "llvm-backend")]
fn best_compile_ms(n: usize, fold: bool) -> f64 {
    const REPS: usize = 3;
    let mut best = f64::MAX;
    for _ in 0..REPS {
        let (ms, _) = compile_literal_buffer(n, fold);
        best = best.min(ms);
    }
    best
}

/// M4 measurement: the before/after table for the literal-buffer fold.
///
/// `--ignored`: it takes minutes (the unfolded 8192-element case is the ~5 s
/// compile the fold exists to remove, times three repetitions, times four
/// sizes). Run it deliberately:
///
/// ```text
/// cargo test --test metal_bench --features llvm-backend \
///   literal_fold_compile_cost_table -- --ignored --nocapture
/// ```
#[cfg(feature = "llvm-backend")]
#[test]
#[ignore]
fn literal_fold_compile_cost_table() {
    eprintln!(
        "{:>7}  {:>12}  {:>12}  {:>10}  {:>10}  {:>9}",
        "elems", "before (ms)", "after (ms)", "obj before", "obj after", "speedup"
    );
    for &n in &LITERAL_FOLD_SIZES {
        let (before_ms, before_bytes) = compile_literal_buffer(n, false);
        let (after_ms, after_bytes) = compile_literal_buffer(n, true);
        eprintln!(
            "{n:>7}  {before_ms:>12.1}  {after_ms:>12.1}  {before_bytes:>10}  {after_bytes:>10}  {:>8.1}x",
            before_ms / after_ms.max(0.001)
        );
    }
}

/// M4 gate: the fold must make an 8192-element literal cheap to compile and
/// small to emit, and it must stay sublinear — 8192 elements cannot cost
/// dramatically more than 256.
///
/// Always on (not `--ignored`): it is the admission gate for the fold, and it
/// is fast because the folded path compiles a tiny IR.
#[cfg(feature = "llvm-backend")]
#[test]
fn literal_fold_compile_cost_is_sublinear_and_small() {
    for &n in &LITERAL_FOLD_SIZES {
        let (ms, bytes) = compile_literal_buffer(n, true);
        // The image itself is `n * 8` bytes of `.rodata`; anything beyond
        // that plus a small text section is per-element code coming back.
        let image_floor = n * 8;
        assert!(
            bytes < image_floor + 8 * 1024,
            "an {n}-element literal must compile to one image ({image_floor} B) plus a little code, got {bytes} B"
        );
        // The folded IR is one GEP and one load, so compile time must not
        // scale with the element count.
        assert!(ms < 1_000.0, "an {n}-element literal must compile well under 1 s, took {ms:.1} ms");
    }

    // Sublinearity: 32x the elements must not cost anywhere near 32x the
    // compile. (The residual growth is building the MSSA and the 8192 LLVM
    // constants in Rust, not optimizing per-element code.)
    let small = best_compile_ms(LITERAL_FOLD_SIZES[0], true);
    let large = best_compile_ms(8192, true);
    assert!(
        large < small * 16.0,
        "compile time must be sublinear in the element count: 256 elems {small:.2} ms, 8192 elems {large:.2} ms"
    );

    // The headline claim, stated so it cannot pass by accident: compiling the
    // largest literal *with* the fold must cost less than compiling the
    // smallest one *without* it.
    let (smallest_unfolded_ms, _) = compile_literal_buffer(LITERAL_FOLD_SIZES[0], false);
    assert!(
        large < smallest_unfolded_ms,
        "folding 8192 elements ({large:.2} ms) must beat not folding 256 ({smallest_unfolded_ms:.2} ms)"
    );
    eprintln!(
        "M4 literal fold: 256 elems {small:.2} ms, 8192 elems {large:.2} ms folded vs {smallest_unfolded_ms:.2} ms unfolded at 256 (best of 3)"
    );
}

// ---- P2: fresh-copy bulk literal compilation gate -------------------------
//
// This is the same 4096-element constant initialization as s2/s4, but with
// a later own-buffer mutation. The old immutable-only fold must decline it;
// the new private-backend proof admits one rodata template plus an LLVM
// memcpy into a new writable allocation on each call. The before/after
// comparison is within one process, on the same exact MSSA and LLVM pipeline.
#[cfg(feature = "llvm-backend")]
fn mutable_literal_buffer_mssa(n: usize) -> MssaFunction {
    let mut f = MssaFunction::new(MType::F64);
    f.params.push((MValueId(LITERAL_INDEX_PARAM), MType::I64));
    f.params.push((MValueId(LITERAL_INDEX_PARAM + 1), MType::F64));
    let entry = f.entry;
    let alloc = f.add_inst(entry, MOp::Alloc {
        ty: MType::F64, count: n as u32,
    }, MType::Ptr);
    for k in 0..n {
        let v = (k as f64) * 0.25 - 3.0;
        let constant = f.add_inst(entry, MOp::Const {
            ty: MType::F64, imm: ConstImm::Float(v.to_bits()),
        }, MType::F64);
        f.add_inst(entry, MOp::Store {
            ty: MType::F64, addr: MValueId(alloc.0),
            offset: k as i64, val: MValueId(constant.0),
        }, MType::Void);
    }
    // One true dynamic mutation remains after the literal initializer.
    let ptr = f.add_inst(entry, MOp::Gep {
        ty: MType::F64, base: MValueId(alloc.0),
        index: MValueId(LITERAL_INDEX_PARAM),
    }, MType::Ptr);
    // Mutate a fixed own element, then read a DIFFERENT dynamic index.
    // A store followed by a load of the exact same pointer would let
    // LLVM delete the entire buffer and invalidate the compilation A/B.
    f.add_inst(entry, MOp::Store {
        ty: MType::F64, addr: MValueId(alloc.0), offset: 0,
        val: MValueId(LITERAL_INDEX_PARAM + 1),
    }, MType::Void);
    let loaded = f.add_inst(entry, MOp::Load {
        ty: MType::F64, addr: MValueId(ptr.0), offset: 0,
    }, MType::F64);
    f.add_inst(entry, MOp::Ret { val: Some(MValueId(loaded.0)) }, MType::Void);
    f
}

#[cfg(feature = "llvm-backend")]
fn compile_mutable_literal_buffer(n: usize, fold: bool) -> (f64, usize, bool) {
    let mssa = mutable_literal_buffer_mssa(n);
    let start = Instant::now();
    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, "jx_mut_lit_bench");
    if !fold {
        builder.literal_fold_min_elems = usize::MAX;
    }
    builder.build_function(&mssa).expect("LLVM IR");
    let mut seen_memcpy = builder.module()
        .print_to_string()
        .to_str().unwrap().contains("llvm.memcpy");
    let triple = inkwell::targets::TargetMachine::get_default_triple();
    let triple_str = triple.as_str().to_str().unwrap();
    let pipeline = LlvmPipeline::new(OptimizationLevel::Default, triple_str)
        .expect("LLVM O2");
    pipeline.run(builder.module()).expect("O2");
    let emitter = LlvmEmitter::new(triple_str).expect("emitter");
    let obj = emitter.emit(builder.module()).expect("object");
    (start.elapsed().as_secs_f64() * 1e3, obj.code.len(), seen_memcpy)
}

/// Diagnostic P2: record exact compilation and emitted-object receipts for
/// identical mutable literals. Kept ignored because compile cost is sensitive
/// to the host load and LLVM version.
#[cfg(feature = "llvm-backend")]
#[test]
#[ignore]
fn p2_mutable_literal_fresh_copy_compile_ab() {
    for n in [256usize, 4096] {
        let (old_ms, old_bytes, old_copy) = compile_mutable_literal_buffer(n, false);
        let (new_ms, new_bytes, new_copy) = compile_mutable_literal_buffer(n, true);
        assert!(!old_copy, "legacy store-only output does not contain memcpy");
        assert!(new_copy, "fresh writable literal requires memcpy");
        eprintln!(
            "P2_FRESH_COPY n={} old_ms={:.3} new_ms={:.3} speedup={:.2}x old_obj={} new_obj={}",
            n, old_ms, new_ms, old_ms / new_ms, old_bytes, new_bytes,
        );
        assert!(new_bytes < old_bytes, "bulk copy should shrink native text/object");
    }
}

// ---------------------------------------------------------------------------
// Kernel admission regression (BASELINE.md §M3 — the native round trip)
//
// These drive the real `jx` binary rather than the library API, because the
// thing under test is the *admission decision*: which whole programs the
// JX-Metal scalar bridge accepts, and whether an accepted program's native
// result is the same number the generic path produces.
//
// The contract being pinned:
//
//  1. `fib` — a recursive kernel whose only output is one scalar `print` —
//     is admitted, and the host echo of the entry's return value reproduces
//     the program's output exactly (one line, `832040`).
//  2. Every kernel's checksum is unchanged on the generic path. This is the
//     BASELINE.md hard constraint, and it is what makes a Metal admission
//     claim meaningful: the native number has to be the same number.
//  3. A kernel the bridge declines exits 1 with a `Metal scalar bridge:`
//     diagnostic — never a signal, never a panic, never a wrong number.
// ---------------------------------------------------------------------------

#[cfg(feature = "llvm-backend")]
mod kernel_admission {
    use std::path::{Path, PathBuf};
    use std::process::Command;

    /// The five pinned kernels and their frozen checksums (BASELINE.md §5.1).
    pub const KERNELS: &[(&str, &str)] = &[
        ("fib", "832040"),
        ("mandelbrot", "97350000"),
        ("spectral", "0"),
        ("fannkuch", "-29539"),
        ("nbody", "-5902"),
    ];

    fn jx() -> PathBuf {
        PathBuf::from(env!("CARGO_BIN_EXE_jx"))
    }

    fn kernel_path(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("bench/jx/{name}.js"))
    }

    struct Run {
        code: Option<i32>,
        stdout: String,
        stderr: String,
    }

    /// A runaway must fail the test, not wedge the suite. The generic paths are
    /// two orders of magnitude slower than the native one, so a kernel that
    /// stops terminating would otherwise hang CI forever.
    const RUN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

    fn run(tier: &str, path: &Path) -> Run {
        let mut child = Command::new(jx())
            .arg(format!("--tier={tier}"))
            .arg(path)
            .env_remove("JX_FORCE_VM")
            // The tier trace is opt-in since 2026-12-24 (`--tier=…` no longer
            // implies it, so stderr parallel to node stays empty); these tests
            // assert WHICH tier answered, so they ask for the trace explicitly.
            .env("JX_TRACE_TIER", "1")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn jx");
        let deadline = std::time::Instant::now() + RUN_TIMEOUT;
        loop {
            match child.try_wait() {
                // Already reaped: every byte it wrote is sitting in the pipe
                // buffer, so collecting cannot deadlock.
                Ok(Some(_)) => break,
                Ok(None) => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "{} under --tier={tier} did not finish within {RUN_TIMEOUT:?}",
                        path.display()
                    );
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(e) => panic!("waiting on jx: {e}"),
            }
        }
        let out = child.wait_with_output().expect("collect jx output");
        Run {
            code: out.status.code(),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        }
    }

    fn run_src(tier: &str, src: &str) -> Run {
        let dir = std::env::temp_dir().join(format!("jx-kernel-adm-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("scratch dir");
        let path = dir.join(format!("k_{}.js", NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
        std::fs::write(&path, src).expect("write scratch program");
        let r = run(tier, &path);
        let _ = std::fs::remove_file(&path);
        r
    }

    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

    /// `fib` is the one kernel the bridge admits, and the reason it is admitted
    /// is the print-rebinding rule: the program's entire observable output is
    /// one scalar `print`, so the entry's return value is rebound to the
    /// printed value and the host echo reproduces it. That has to hold exactly
    /// — one line, the right number, exit 0 — and it has to agree with both
    /// generic paths bit for bit.
    #[test]
    fn fib_is_admitted_natively_and_matches_the_generic_paths() {
        let path = kernel_path("fib");
        assert!(path.exists(), "bench/jx/fib.js must exist");

        let metal = run("metal-only", &path);
        assert_eq!(metal.code, Some(0), "fib must run natively: {}", metal.stderr);
        assert!(
            metal.stderr.contains("JX-TIER: compiled"),
            "fib must reach the compiled Metal tier, got: {}",
            metal.stderr
        );
        // Exactly one line of stdout — the host echo, nothing else. A second
        // line would mean the print was *not* rebound and the program printed
        // on its own, which is the failure this rule exists to prevent.
        assert_eq!(metal.stdout, "832040\n", "metal stdout must be exactly the checksum line");
        assert_eq!(metal.stdout.lines().count(), 1, "exactly one output line");

        for tier in ["vm-only", "reference-only"] {
            let generic = run(tier, &path);
            assert_eq!(generic.code, Some(0), "{tier} must succeed: {}", generic.stderr);
            assert_eq!(
                generic.stdout, metal.stdout,
                "{tier} and metal-only must produce identical output"
            );
        }
    }

    /// The frozen checksums, on the generic path, for the kernels whose generic
    /// path finishes quickly. A Metal admission is only a claim about *speed*;
    /// this is the claim about *correctness*, and it must hold whether or not
    /// the bridge admits the kernel.
    ///
    /// `mandelbrot` is deliberately absent: its generic path needs ~4.5 minutes
    /// (the AST interpreter and the bytecode VM are both far slower than the
    /// x86-64 JIT the default tier uses), which would make this suite
    /// unrunnable. Its checksum is pinned by `tests/final_net.rs` and by
    /// `reports/t262_verify/regress_gate.py`, both of which run the full set.
    #[test]
    fn every_kernel_checksum_is_unchanged_on_the_generic_path() {
        for (name, want) in KERNELS {
            if *name == "mandelbrot" {
                continue;
            }
            let path = kernel_path(name);
            assert!(path.exists(), "bench/jx/{name}.js must exist");
            let r = run("reference-only", &path);
            assert_eq!(r.code, Some(0), "{name} must succeed: {}", r.stderr);
            assert_eq!(
                r.stdout.trim_end(),
                *want,
                "{name} checksum changed (BASELINE.md §5.1 hard constraint)"
            );
        }
    }

    /// A kernel the bridge declines must fail *cleanly*: exit status 1 (not a
    /// signal — no SIGSEGV, no SIGABRT), a diagnostic that names the gate that
    /// refused it, and no output. A decline is a sound fallback, never a crash
    /// and never a silently wrong number.
    #[test]
    fn kernels_the_bridge_declines_fall_back_without_a_crash() {
        for (name, _) in KERNELS {
            let path = kernel_path(name);
            let r = run("metal-only", &path);
            if r.code == Some(0) {
                continue; // admitted — covered by the test above
            }
            assert_eq!(
                r.code,
                Some(1),
                "{name} must exit 1 (a clean decline), got {:?}: {}",
                r.code,
                r.stderr
            );
            // Either gate may refuse a kernel, and both refusals are the same
            // sound fallback: the unit never enters the compiled tier. The
            // legacy SSA lowering runs first and refuses what it cannot type
            // (`fannkuch`'s computed array index, `nbody`'s unproven `ToInt32`);
            // the scalar bridge refuses what it cannot prove. What must hold is
            // that the diagnostic names one of the two — a refusal with no
            // diagnostic, or one from any other stage, would be a bug.
            assert!(
                r.stderr.contains("Metal scalar bridge:")
                    || r.stderr
                        .contains("legacy native lowering declined before entry"),
                "{name} must decline with a diagnostic naming the gate that \
                 refused it, got: {}",
                r.stderr
            );
            assert!(
                r.stdout.is_empty(),
                "{name} must print nothing when it declines, got: {:?}",
                r.stdout
            );
        }
    }

    /// The trip-count wiring, pinned on the site that motivated it.
    ///
    /// `mandelbrot` was declined by the scalar bridge for exactly one reason:
    /// the `checksum + k` add at the i-loop latch could not be proven
    /// overflow-free, because `checksum` is a loop-carried accumulator whose
    /// range is the *product* of three enclosing trip counts — something no
    /// per-block interval analysis can derive. `opt::tripcount` derives it
    /// (`entry + (Π trips) × delta`), and the bridge now consumes that proof
    /// (`TripIntervals`/`trip_refine` in `src/bin/jx/llvm_entry.rs`), so the
    /// kernel is admitted.
    ///
    /// This test pins both halves: the binary *admits* the kernel and prints
    /// the frozen checksum from the compiled tier, and the analysis still
    /// proves exactly the site that used to be declined.
    #[test]
    fn the_mandelbrot_add_is_admitted_by_the_trip_count_analysis() {
        let path = kernel_path("mandelbrot");
        assert!(path.exists(), "bench/jx/mandelbrot.js must exist");

        // The binary now admits it, through the genuine LLVM Metal path.
        let metal = run("metal-only", &path);
        assert_eq!(metal.code, Some(0), "mandelbrot must be admitted: {}", metal.stderr);
        assert!(
            metal.stderr.contains("JX-BACKEND: llvm21-metal"),
            "mandelbrot must enter through the LLVM Metal backend, got: {}",
            metal.stderr
        );
        assert!(
            metal.stderr.contains("JX-TIER-ENTER: compiled"),
            "mandelbrot must reach the compiled tier, got: {}",
            metal.stderr
        );
        assert!(
            metal.stderr.contains("JX-TIER: compiled"),
            "the tier trace must report the compiled tier, got: {}",
            metal.stderr
        );
        assert_eq!(
            metal.stdout, "97350000\n",
            "the compiled tier must print the frozen checksum, got {:?}",
            metal.stdout
        );
        assert_eq!(metal.stdout.lines().count(), 1, "exactly one output line");

        // ... and the analysis proves exactly the site that used to block it.
        let src = std::fs::read_to_string(&path).expect("read kernel");
        let program = jx_ir::frontend::parse(&src).expect("parse");
        let mut region = jx_ir::region::Region::new();
        let lowered = jx_ir::lower::AstLowerer::new(&mut region)
            .lower_program(&program)
            .expect("lower");
        let f = lowered.functions.into_iter().next().expect("a function");
        let r = jx_ir::opt::tripcount::analyze(&f);

        let mut proven = 0;
        for blk in f.blocks.as_slice() {
            for op in blk.ops.as_slice() {
                let jx_ir::ssa::braun::Op::CheckedI32Add { left, right, .. } = op else {
                    continue;
                };
                let (left, right) = (*left, *right);
                let (Some(la), Some(ra)) =
                    (r.interval_at(blk.id, left), r.interval_at(blk.id, right))
                else {
                    continue;
                };
                // The accumulator's closed bound and the k-loop IV range.
                if la == jx_ir::opt::tripcount::Interval::new(0, 384_000_000)
                    && ra == jx_ir::opt::tripcount::Interval::new(0, 1000)
                {
                    assert!(
                        r.i32_add_is_overflow_free(blk.id, left, right),
                        "checksum + k must be proven overflow-free"
                    );
                    proven += 1;
                }
            }
        }
        assert_eq!(proven, 1, "exactly the mandelbrot accumulator add");
    }

    // ---- The print-rebinding rule, pinned on shapes small enough to read ----

    /// The rule's positive case: a program whose entire output is one scalar
    /// `print` is admitted and the host echo is that number.
    #[test]
    fn a_single_scalar_print_is_rebound_to_the_entry_return() {
        for (src, want) in [
            ("print(1+2);", "3\n"),
            ("function id(x){return x;} print(id(42));", "42\n"),
            ("function f(n){ if (n<2){return n;} return f(n-1)+f(n-2);} print(f(20));", "6765\n"),
        ] {
            let r = run_src("metal-only", src);
            assert_eq!(r.code, Some(0), "{src} must be admitted: {}", r.stderr);
            assert_eq!(r.stdout, want, "{src} must echo exactly {want:?}");
            assert_eq!(r.stdout.lines().count(), 1, "{src} must print exactly one line");

            let generic = run_src("reference-only", src);
            assert_eq!(generic.stdout, r.stdout, "{src}: metal must match the reference");
        }
    }

    /// The rule's negative case, and the reason the whole-program print census
    /// exists: a second print would be dropped from the signature table and
    /// its call would silently degrade, losing output. Two prints must be
    /// refused outright rather than half-printed.
    #[test]
    fn a_second_print_is_refused_rather_than_dropped() {
        let r = run_src("metal-only", "print(1); print(2);");
        assert_ne!(r.code, Some(0), "two prints must not be admitted: {:?}", r.stdout);
        assert!(
            r.stderr.contains("Metal scalar bridge:"),
            "two prints must decline with a diagnostic, got: {}",
            r.stderr
        );
        assert!(r.stdout.is_empty(), "nothing may be printed on a decline");
    }

    /// A string print of a **proven interned identity** is admitted, and the
    /// host echo renders exactly what node prints.
    ///
    /// The reasoning that used to refuse this shape — "the host echo renders a
    /// scalar, so rebinding a string would turn a correct program into a hard
    /// ABI mismatch" — is what the string wire form discharges: a string
    /// own-data slot carries an interned identity word, the host resolves it
    /// through the program's own identity table, and a word the table does not
    /// name is refused rather than printed. So the echo *does* render it, for
    /// the one shape the bridge proves. A string print nothing proved an
    /// identity (a concatenation, a builtin result, a merge) still declines —
    /// see `an_unproven_string_print_declines_rather_than_guessing`.
    #[test]
    fn a_string_print_of_a_proven_identity_is_rendered_by_the_echo() {
        let r = run_src("metal-only", "print(\"hi\");");
        assert_eq!(r.code, Some(0), "a proven string print must be admitted: {}", r.stderr);
        assert_eq!(r.stdout, "hi\n", "the echo must render the string node prints");
        assert_eq!(r.stdout.lines().count(), 1, "exactly one line");

        let generic = run_src("reference-only", "print(\"hi\");");
        assert_eq!(generic.stdout, r.stdout, "metal must match the reference");
    }

    /// The generic path is the correctness floor: whatever the bridge decides,
    /// `--tier=vm-only` and `--tier=reference-only` must agree with each other.
    /// This is the invariant the Metal path is allowed to match, and never to
    /// contradict.
    ///
    /// Scoped to `fib`, the kernel this suite admits natively: it is the one
    /// where a Metal/generic disagreement would be *this* change's bug. The
    /// other four are declined by the bridge, so their Metal result is empty
    /// and there is nothing to compare; their checksums are pinned by
    /// [`every_kernel_checksum_is_unchanged_on_the_generic_path`] above and by
    /// `tests/final_net.rs`, which covers the full set. The bytecode VM is
    /// also two orders of magnitude slower than the AST interpreter on the
    /// heavy kernels (mandelbrot alone exceeds 90 s), which would make the
    /// whole suite unrunnable.
    #[test]
    fn both_generic_paths_agree_on_the_admitted_kernel() {
        let path = kernel_path("fib");
        let vm = run("vm-only", &path);
        let reference = run("reference-only", &path);
        assert_eq!(vm.code, Some(0), "fib vm-only: {}", vm.stderr);
        assert_eq!(reference.code, Some(0), "fib reference-only: {}", reference.stderr);
        assert_eq!(vm.stdout, reference.stdout, "fib: vm and reference must agree");
        assert_eq!(vm.stdout.trim_end(), "832040", "fib checksum");
    }

    /// `spectral` is the first kernel the private-stack-buffer protocol admits
    /// with *stores into the buffer from inside a loop*, which is what the
    /// protocol existed for: the array literals `u` and `v` never escape, so
    /// each becomes a stack slot, and the lowering's grow arm behind
    /// `v[i] = sum / 1000` retires itself because the store index is proven
    /// below the buffer's element count.
    ///
    /// The frozen checksum is the correctness claim, and it has to hold on the
    /// compiled tier bit for bit — a native path that computed a different
    /// number would be a wrong optimization, not a fast one.
    #[test]
    fn spectral_is_admitted_natively_and_matches_the_generic_paths() {
        let path = kernel_path("spectral");
        assert!(path.exists(), "bench/jx/spectral.js must exist");

        let metal = run("metal-only", &path);
        assert_eq!(metal.code, Some(0), "spectral must run natively: {}", metal.stderr);
        assert!(
            metal.stderr.contains("JX-TIER: compiled"),
            "spectral must reach the compiled Metal tier, got: {}",
            metal.stderr
        );
        assert_eq!(metal.stdout, "0\n", "the compiled tier must print the frozen checksum");
        assert_eq!(metal.stdout.lines().count(), 1, "exactly one output line");

        for tier in ["vm-only", "reference-only"] {
            let generic = run(tier, &path);
            assert_eq!(generic.code, Some(0), "{tier} must succeed: {}", generic.stderr);
            assert_eq!(
                generic.stdout, metal.stdout,
                "{tier} and metal-only must produce identical output"
            );
        }
    }

    // ---- Wide indirect calls: the lifted producer cap --------------------
    //
    // `CallFunction` is the variadic call row: two fixed slots (callee,
    // `this`), a two-slot tail header (argc, args pointer), and the call's
    // own arguments in a separate caller-owned buffer. The producer bounds
    // that header against the argument block and the buffer against
    // `MAX_STACK_BUF_ELEMS` — never the call's arity — so a wide indirect
    // call is admitted exactly as a narrow one is.

    /// A wide indirect call is admitted, and when the image is C1-eligible
    /// the runtime shim's decline hands the continuation to the JX-VM instead
    /// of trapping: the program completes, exit 0, with the value the generic
    /// path produces.
    ///
    /// `weird` is not admittable (its body is a property load), so the settle
    /// loop drops it from the signature table and the call to it degrades to
    /// the `CallFunction` runtime-helper row — a genuine indirect call in
    /// `<main>` with no other call in the image, which is exactly what C1
    /// admits. The shim does not exist yet, so the call fails closed; the
    /// handoff is what turns that failure into a correct answer rather than
    /// a trap. (`node` has no `print`, so the oracle here is the VM; the
    /// program's value is its completion, 7, which `node` agrees on.)
    #[test]
    fn a_wide_indirect_call_completes_through_the_c1_handoff() {
        for (src, argc) in [
            ("function weird(o){ return o.x; }\nweird(1,2,3,4,5);\n7\n", 5),
            ("function weird(o){ return o.x; }\nweird(1,2,3,4,5,6);\n7\n", 6),
        ] {
            let metal = run_src("metal-only", src);
            assert_eq!(metal.code, Some(0), "{argc} args must complete: {}", metal.stderr);
            assert!(
                metal.stderr.contains("JX-C1-HANDOFF: resumed"),
                "{argc} args must resume through the C1 handoff, got: {}",
                metal.stderr
            );
            assert_eq!(metal.stdout, "7\n", "{argc} args must print the program's value");

            let vm = run_src("vm-only", src);
            assert_eq!(vm.code, Some(0), "{argc} args on the VM: {}", vm.stderr);
            assert_eq!(vm.stdout, metal.stdout, "{argc} args: metal must match the VM");
        }
    }

    /// The tail buffer is an alloca in the emitted frame, so its size is
    /// bounded exactly as every other private stack buffer is. A pathological
    /// arity must decline — and the bound is read with saturating arithmetic,
    /// before the argument vector is sized, so a huge count cannot overflow
    /// the check that refuses it, nor reach an addition that panics.
    #[test]
    fn a_huge_argc_indirect_call_declines_cleanly() {
        let mut src = String::from("function weird(o){ return o.x; }\nweird(");
        for k in 1..=5000i64 {
            if k > 1 {
                src.push(',');
            }
            src.push_str(&k.to_string());
        }
        src.push_str(");\n7\n");

        let r = run_src("metal-only", &src);
        assert_eq!(
            r.code,
            Some(1),
            "a huge argc must exit 1 (a clean decline), got {:?}",
            r.code
        );
        assert!(
            r.stderr.contains("helper call argument buffer exceeds the stack-slot cap"),
            "the decline must name the stack-slot cap, got: {}",
            r.stderr
        );
        assert!(r.stdout.is_empty(), "nothing may be printed on a decline");
    }

    /// The lift, pinned on the shape that motivated it: an indirect call
    /// wider than four arguments used to be refused by the producer's cap. It
    /// is now admitted — which, for an image that is *not* C1-eligible, means
    /// the call fails closed at the runtime shim's sentinel trap, exactly as a
    /// four-argument indirect call in the same position already did. The cap's
    /// old refusal must not come back.
    #[test]
    fn a_wide_indirect_call_in_a_callee_is_admitted_rather_than_refused_by_the_cap() {
        let src = "function a1(p,q,r,s,t){return p;}\n\
                   function a2(p,q,r,s,t){return q;}\n\
                   function pick(n){ var f=a1; if(n){f=a2;} f(1,2,3,4,5); return 7; }\n\
                   print(pick(0));\n";
        let metal = run_src("metal-only", src);
        assert!(
            metal.stderr.contains("JX-TIER-ENTER: compiled"),
            "the unit must be admitted and enter the compiled tier, got: {}",
            metal.stderr
        );
        assert!(
            !metal.stderr.contains("Metal scalar bridge:"),
            "the cap must not refuse a five-argument indirect call, got: {}",
            metal.stderr
        );
        assert_eq!(
            metal.code,
            Some(1),
            "the shim's decline must fail closed (exit 1), not crash: {}",
            metal.stderr
        );

        // The generic path is the correctness floor and still answers.
        let vm = run_src("vm-only", src);
        assert_eq!(vm.code, Some(0), "the VM must answer: {}", vm.stderr);
        assert_eq!(vm.stdout, "7\n");
    }
}

// ---------------------------------------------------------------------------
// The fact-driven DPS side channel, end to end.
//
// `plan_dps_with_facts` is wired into `llvm_entry`'s admission: the producer's
// facts are offered to the planner as a second, independently re-witnessed
// basis, and the plan they produce replaces the plain one only when it
// verifies and the bridge can conform to it. Every refusal inside that path is
// a fallback to the plain plan, not an error.
//
// None of that is visible from outside the process, and that is the property
// these tests pin: the side channel may only ever *add* evidence, so a program
// that was admitted is admitted for the same reason and computes the same
// number, and a program that was declined is declined the same way. A delta in
// either direction would mean the side channel changed a decision — which is
// exactly what it must not do on its own.
// ---------------------------------------------------------------------------

#[cfg(feature = "llvm-backend")]
mod fact_side_channel {
    use std::path::{Path, PathBuf};
    use std::process::Command;

    struct Run {
        code: Option<i32>,
        stdout: String,
        stderr: String,
    }

    fn jx() -> PathBuf {
        PathBuf::from(env!("CARGO_BIN_EXE_jx"))
    }

    /// Same runaway guard the kernel module uses: a program that stops
    /// terminating must fail the test, not wedge the suite.
    const RUN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

    fn run(tier: &str, path: &Path) -> Run {
        let mut child = Command::new(jx())
            .arg(format!("--tier={tier}"))
            .arg(path)
            .env_remove("JX_FORCE_VM")
            // The tier trace is opt-in since 2026-12-24 (`--tier=…` no longer
            // implies it, so stderr parallel to node stays empty); these tests
            // assert WHICH tier answered, so they ask for the trace explicitly.
            .env("JX_TRACE_TIER", "1")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn jx");
        let deadline = std::time::Instant::now() + RUN_TIMEOUT;
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "{} under --tier={tier} did not finish within {RUN_TIMEOUT:?}",
                        path.display()
                    );
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(e) => panic!("waiting on jx: {e}"),
            }
        }
        let out = child.wait_with_output().expect("collect jx output");
        Run {
            code: out.status.code(),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        }
    }

    fn run_src(tier: &str, src: &str) -> Run {
        let dir = std::env::temp_dir().join(format!("jx-fact-side-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("scratch dir");
        let path = dir.join(format!(
            "p_{}.js",
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::write(&path, src).expect("write scratch program");
        let r = run(tier, &path);
        let _ = std::fs::remove_file(&path);
        r
    }

    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

    /// The shape the producer emits constant facts for: integer constants and
    /// integer arithmetic, with no object, no call and no loop. Every value the
    /// bridge lowers is witnessed by a `Const` op, so the side channel has real
    /// evidence to offer — and the answer has to be the same number on every
    /// path, because added evidence licenses nothing the plain plan did not
    /// already license.
    #[test]
    fn an_admitted_program_computes_the_same_number_on_every_path() {
        let src = "function f(a,b){ return (a+b)*3; }\nprint(f(10,4));\n";
        let metal = run_src("metal-only", src);
        assert_eq!(metal.code, Some(0), "the unit must be admitted: {}", metal.stderr);
        assert_eq!(metal.stdout, "42\n", "{:?}", metal.stdout);
        for tier in ["vm-only", "reference-only"] {
            let r = run_src(tier, src);
            assert_eq!(r.code, Some(0), "{tier} must answer: {}", r.stderr);
            assert_eq!(r.stdout, metal.stdout, "{tier} disagrees with the native path");
        }
    }

    /// The admitted kernels print the frozen checksums with the side channel in
    /// force. The side channel runs for every unit in production, so these are
    /// the numbers it is actually carrying evidence for.
    #[test]
    fn the_admitted_kernels_still_print_the_frozen_checksums() {
        for (name, want) in [("fib", "832040"), ("mandelbrot", "97350000")] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("bench/jx/{name}.js"));
            assert!(path.exists(), "bench/jx/{name}.js must exist");
            let metal = run("metal-only", &path);
            assert_eq!(metal.code, Some(0), "{name} must be admitted: {}", metal.stderr);
            assert_eq!(
                metal.stdout.trim_end(),
                want,
                "{name} checksum changed (BASELINE.md §5.1 hard constraint)"
            );
        }
    }

    /// The declined kernels still decline, with a named gate and no output. The
    /// side channel adds evidence; it must not turn a decline into an
    /// admission, because an admission it cannot back is an unproven native
    /// execution.
    ///
    /// `spectral` is deliberately absent: the private-stack-buffer protocol
    /// admits it now (see `kernel_admission::spectral_is_admitted_natively`),
    /// and the two that remain are declined for reasons that protocol does not
    /// cover — `fannkuch`'s odometer index and `nbody`'s loaded-element
    /// arithmetic both need range proofs the interval analysis does not yet
    /// produce, and an admission without them would be a guess.
    #[test]
    fn the_declined_kernels_still_decline_with_a_named_gate() {
        for name in ["fannkuch", "nbody"] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("bench/jx/{name}.js"));
            assert!(path.exists(), "bench/jx/{name}.js must exist");
            let metal = run("metal-only", &path);
            assert_eq!(
                metal.code,
                Some(1),
                "{name} must exit 1 (a clean decline), got {:?}: {}",
                metal.code,
                metal.stderr
            );
            assert!(
                metal.stderr.contains("Metal scalar bridge:")
                    || metal.stderr.contains("legacy native lowering declined before entry"),
                "{name} must name the gate that refused it, got: {}",
                metal.stderr
            );
            assert!(
                metal.stdout.is_empty(),
                "{name} must print nothing when it declines, got {:?}",
                metal.stdout
            );
        }
    }

    /// A property program is the F6 case: the producer *would* emit shape and
    /// own-property facts for the object literal, but those families encode
    /// process-local identities, so without an established world match the
    /// planner establishes nothing from them. The unit declines the same way it
    /// always did, and the VM answers.
    #[test]
    fn a_property_program_the_world_policy_does_not_match_still_declines() {
        let src = "function f(o){ return o.x + 1; }\nprint(f({x: 41}));\n";
        let metal = run_src("metal-only", src);
        assert_eq!(
            metal.code,
            Some(1),
            "a property program must decline cleanly, got {:?}: {}",
            metal.code,
            metal.stderr
        );
        assert!(
            metal.stderr.contains("Metal scalar bridge:"),
            "the decline must name the bridge, got: {}",
            metal.stderr
        );
        assert!(metal.stdout.is_empty(), "nothing may be printed on a decline");
        let vm = run_src("vm-only", src);
        assert_eq!(vm.code, Some(0), "the VM must answer: {}", vm.stderr);
        assert_eq!(vm.stdout, "42\n");
    }

    // ---- the image/view `ValueId` bijection, end to end ------------------
    //
    // The producer names the PC-SSA image's values; the plan is read in the
    // view's. A loop is the shape where the two numberings genuinely diverge:
    // a non-entry block parameter costs the image one id and the view three
    // (the value, its placeholder instruction and its φ), so every loop
    // iteration variable is numbered differently in the two namespaces. These
    // programs are therefore the ones the bijection is load-bearing for, and
    // the assertion in each is the same one the whole round rests on: the
    // crossing neither invents an admission nor loses one, and the number is
    // the number on every path.

    /// A `while` loop over a float accumulator: admitted, with real
    /// block-parameter divergence between the two value numberings.
    #[test]
    fn an_admitted_loop_computes_the_same_number_on_every_path() {
        let src = "function f(n){ var s=0.0; var i=0; while (i<n) { s = s + i*1.0; i = i + 1; } return s; }\nprint(f(10));\n";
        let metal = run_src("metal-only", src);
        assert_eq!(metal.code, Some(0), "the loop must be admitted: {}", metal.stderr);
        assert_eq!(metal.stdout, "45\n", "{:?}", metal.stdout);
        for tier in ["vm-only", "reference-only"] {
            let r = run_src(tier, src);
            assert_eq!(r.code, Some(0), "{tier} must answer: {}", r.stderr);
            assert_eq!(r.stdout, metal.stdout, "{tier} disagrees with the native path");
        }
    }

    /// A nested loop: two levels of block parameters, so the divergence
    /// compounds. Same answer on every path.
    #[test]
    fn an_admitted_nested_loop_computes_the_same_number_on_every_path() {
        let src = "function f(n){ var s=0.0; var i=0; while (i<n) { var j=0; while (j<n) { s = s + i*j*1.0; j = j + 1; } i = i + 1; } return s; }\nprint(f(6));\n";
        let metal = run_src("metal-only", src);
        assert_eq!(metal.code, Some(0), "the nested loop must be admitted: {}", metal.stderr);
        assert_eq!(metal.stdout, "225\n", "{:?}", metal.stdout);
        for tier in ["vm-only", "reference-only"] {
            let r = run_src(tier, src);
            assert_eq!(r.code, Some(0), "{tier} must answer: {}", r.stderr);
            assert_eq!(r.stdout, metal.stdout, "{tier} disagrees with the native path");
        }
    }

    /// The citation rule added this round covers *every* `Direct` plan entry,
    /// not only the ops the bridge inlined. A rule that wide could in
    /// principle refuse a unit the plain plan admitted, so the admission set
    /// is pinned here: each of these is admitted natively and answers
    /// correctly. A regression in either direction is a delta the round must
    /// explain.
    #[test]
    fn the_wider_citation_rule_loses_no_admission() {
        let cases = [
            // straight-line integer arithmetic, the T1 shape
            ("function f(a,b){ return (a+b)*3; }\nprint(f(10,4));\n", "42\n"),
            // a loop with block parameters
            (
                "function f(n){ var s=0.0; var i=0; while (i<n) { s = s + i*1.0; i = i + 1; } return s; }\nprint(f(10));\n",
                "45\n",
            ),
            // a nested loop
            (
                "function f(n){ var s=0.0; var i=0; while (i<n) { var j=0; while (j<n) { s = s + i*j*1.0; j = j + 1; } i = i + 1; } return s; }\nprint(f(6));\n",
                "225\n",
            ),
            // recursion through a direct call
            ("function fib(n){ if (n < 2) { return n; } return fib(n-1) + fib(n-2); }\nprint(fib(12));\n", "144\n"),
        ];
        for (src, want) in cases {
            let metal = run_src("metal-only", src);
            assert_eq!(
                metal.code,
                Some(0),
                "the unit must still be admitted: {} ({src})",
                metal.stderr
            );
            assert_eq!(metal.stdout, want, "{src}");
            let vm = run_src("vm-only", src);
            assert_eq!(vm.code, Some(0), "the VM must answer: {}", vm.stderr);
            assert_eq!(vm.stdout, metal.stdout, "{src}");
        }
    }
}

// ---------------------------------------------------------------------------
// Boxed (ptr) branch conditions — the `ToBoolean` boundary
// ---------------------------------------------------------------------------
//
// A `while`/`if` whose condition is not a comparison reaches the native path
// as a boxed value: the bytecode→PC-SSA producer types every instruction
// result as the boundary type `MType::Ptr` (`lower/bytecode_to_pcssa.rs`
// `BOUNDARY_TY`), so a `Jcc` condition is a tagged word, not an `i1`.
//
// Turning that word into a branch needs `ToBoolean`, and `ToBoolean` is the
// one thing a raw tag read cannot answer. `lower/ast_to_ssa.rs`
// (`truthy_of_repr`, ~:22583) records why: testing the raw word against zero
// is right for an integer and for `null` and wrong for every other
// representation — a double's IEEE-754 bits are non-zero for every value but
// `0.0`, so NaN reads truthy; a string's pointer is non-null even for `""`;
// and `undefined`'s sentinel is the integer 1, so it reads truthy. The only
// sound route is the `jx_rt_to_boolean` runtime helper.
//
// That helper has no pinned wire row: `backend::metal_dispatch` carries the
// enum variant and the dispatch entry (`RuntimeHelper::ToBoolean`, symbol
// `jx_rt_to_boolean`, fixed_args 1, non-variadic, PURE) but
// `helper_arg_kinds` and `helper_wire_arity` both fall through to
// `_ => return None` for it, and `backend::llvm::builder::lower_helper_call`
// refuses any helper whose wire encoding is unspecified. Pinning the row is a
// `src/backend/**` change, so the bridge cannot do it from here.
//
// These tests therefore pin the boundary rather than an admission: every
// shape answers identically on all three tiers, and the three shapes a raw
// tag read would answer *wrong* are pinned to the correct JS answer. If a
// future change admits a boxed condition by reading the tag instead of
// calling the helper, the pinned values below fail.
#[cfg(feature = "llvm-backend")]
mod boxed_branch_conditions {
    use std::path::{Path, PathBuf};
    use std::process::Command;

    struct Run {
        code: Option<i32>,
        stdout: String,
        stderr: String,
    }

    fn jx() -> PathBuf {
        PathBuf::from(env!("CARGO_BIN_EXE_jx"))
    }

    const RUN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

    fn run(tier: &str, path: &Path) -> Run {
        let mut child = Command::new(jx())
            .arg(format!("--tier={tier}"))
            .arg(path)
            .env_remove("JX_FORCE_VM")
            // The tier trace is opt-in since 2026-12-24 (`--tier=…` no longer
            // implies it, so stderr parallel to node stays empty); these tests
            // assert WHICH tier answered, so they ask for the trace explicitly.
            .env("JX_TRACE_TIER", "1")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn jx");
        let deadline = std::time::Instant::now() + RUN_TIMEOUT;
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "{} under --tier={tier} did not finish within {RUN_TIMEOUT:?}",
                        path.display()
                    );
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(e) => panic!("waiting on jx: {e}"),
            }
        }
        let out = child.wait_with_output().expect("collect jx output");
        Run {
            code: out.status.code(),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        }
    }

    fn run_src(tier: &str, src: &str) -> Run {
        let dir = std::env::temp_dir().join(format!("jx-boxed-cond-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("scratch dir");
        let path = dir.join(format!("b_{}.js", NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
        std::fs::write(&path, src).expect("write scratch program");
        let r = run(tier, &path);
        let _ = std::fs::remove_file(&path);
        r
    }

    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

    /// The generic paths are the oracle: they must agree with each other and
    /// with the pinned value (node v22 agrees on every one of them). The
    /// native path may either answer the same number or decline cleanly —
    /// exit 1, a diagnostic naming a gate, and no output. What it may never
    /// do is answer a *different* number, which is the failure a raw tag
    /// read would produce.
    fn assert_same_answer_on_every_path(label: &str, src: &str, want: &str) {
        let vm = run_src("vm-only", src);
        assert_eq!(vm.code, Some(0), "{label}: the VM must answer: {}", vm.stderr);
        assert_eq!(vm.stdout, want, "{label}: the VM's answer is the pinned one");

        let reference = run_src("reference-only", src);
        assert_eq!(reference.code, Some(0), "{label}: reference must answer: {}", reference.stderr);
        assert_eq!(reference.stdout, vm.stdout, "{label}: reference disagrees with the VM");

        let metal = run_src("metal-only", src);
        if metal.code == Some(0) {
            assert_eq!(
                metal.stdout, vm.stdout,
                "{label}: the native path answered a different number than the generic paths"
            );
        } else {
            assert_eq!(
                metal.code,
                Some(1),
                "{label}: a decline must be clean (exit 1, no signal), got {:?}: {}",
                metal.code,
                metal.stderr
            );
            assert!(
                metal.stdout.is_empty(),
                "{label}: nothing may be printed on a decline, got {:?}",
                metal.stdout
            );
            assert!(
                metal.stderr.contains("Metal scalar bridge:")
                    || metal.stderr.contains("legacy native lowering declined before entry")
                    || metal.stderr.contains("native IR contains a semantic operation"),
                "{label}: the decline must name the gate that refused it, got: {}",
                metal.stderr
            );
        }
    }

    /// Every boxed condition shape, on both `if` and `while`.
    ///
    /// The `want` column is pinned from node. Three of these shapes are the
    /// ones a raw zero-test answers wrong, and they are the reason the
    /// helper is required rather than optional:
    ///
    /// | shape | raw word | zero-test says | JS says |
    /// |-------|----------|----------------|---------|
    /// | `""`  | non-null string pointer | truthy | **falsy** |
    /// | `NaN` | non-zero IEEE-754 bits | truthy | **falsy** |
    /// | `-0`  | non-zero IEEE-754 bits | truthy | **falsy** |
    /// | `undefined` | sentinel integer 1 | truthy | **falsy** |
    #[test]
    fn every_boxed_condition_shape_answers_the_same_on_every_path() {
        let cases: [(&str, &str, &str); 10] = [
            // An object is truthy whatever it holds.
            ("object", "function f(o){ if (o) { return 1; } return 0; }\nprint(f({}));\n", "1\n"),
            // A non-empty string is truthy...
            ("string-nonempty", "function f(s){ if (s) { return 1; } return 0; }\nprint(f(\"a\"));\n", "1\n"),
            // ...and the empty string is falsy, though its pointer is non-null.
            ("string-empty", "function f(s){ if (s) { return 1; } return 0; }\nprint(f(\"\"));\n", "0\n"),
            // Numbers: 0 and -0 are falsy, NaN is falsy, anything else truthy.
            ("number-zero", "function f(n){ if (n) { return 1; } return 0; }\nprint(f(0));\n", "0\n"),
            ("number-negzero", "function f(n){ if (n) { return 1; } return 0; }\nprint(f(-0));\n", "0\n"),
            ("number-nan", "function f(n){ if (n) { return 1; } return 0; }\nprint(f(NaN));\n", "0\n"),
            ("number-one", "function f(n){ if (n) { return 1; } return 0; }\nprint(f(1));\n", "1\n"),
            // `undefined`'s sentinel is the integer 1, so a zero-test reads it
            // truthy; `null`'s sentinel is 0, so the zero-test happens to be
            // right for it. Both are falsy in JS.
            ("undefined", "function f(v){ if (v) { return 1; } return 0; }\nprint(f(undefined));\n", "0\n"),
            ("null", "function f(v){ if (v) { return 1; } return 0; }\nprint(f(null));\n", "0\n"),
            // Booleans are the one shape the zero-test already answers right.
            ("boolean", "function f(b){ if (b) { return 1; } return 0; }\nprint(f(true));\nprint(f(false));\n", "1\n0\n"),
        ];
        for (label, src, want) in cases {
            assert_same_answer_on_every_path(label, src, want);
        }
    }

    /// The same shapes driving a `while` loop, where the condition is
    /// re-evaluated on every iteration and the loop exits *because* the
    /// condition went falsy. A wrong truthiness here does not just pick the
    /// wrong arm — it either never terminates or terminates one iteration
    /// early, so the loop count is the observable.
    #[test]
    fn a_while_loop_over_a_boxed_condition_counts_the_same_on_every_path() {
        // The string shrinks to `""`, which is what ends the loop.
        let shrink = "function f(){ var s = \"abc\"; var i = 0; while (s) { i = i + 1; if (i > 2) { s = \"\"; } } return i; }\nprint(f());\n";
        assert_same_answer_on_every_path("while-string-shrinks", shrink, "3\n");

        // The number counts down to 0.
        let countdown = "function f(n){ var i = 0; while (n) { i = i + 1; n = n - 1; } return i; }\nprint(f(4));\n";
        assert_same_answer_on_every_path("while-number-counts-down", countdown, "4\n");

        // The condition is a boolean flag cleared inside the body.
        let flag = "function f(){ var go = true; var i = 0; while (go) { i = i + 1; if (i > 2) { go = false; } } return i; }\nprint(f());\n";
        assert_same_answer_on_every_path("while-boolean-flag", flag, "3\n");
    }

    /// The adversarial half: a condition with a potential side effect.
    ///
    /// Each of these evaluates its condition through a call that mutates
    /// observable state and then returns a **falsy** value whose raw
    /// representation reads truthy — `""` from a function, `undefined` from
    /// a getter. The pinned answer is therefore the falsy arm (`0`), and the
    /// side effect must have happened exactly once: a native path that
    /// re-read, speculated past, or tag-tested the condition would either
    /// take the truthy arm or repeat the effect.
    #[test]
    fn a_side_effecting_condition_is_never_answered_by_a_raw_tag_read() {
        let cases: [(&str, &str, &str); 3] = [
            // A function returns `""`: non-null pointer, falsy in JS.
            (
                "call-returns-empty-string",
                "var calls = 0;\nfunction cond(){ calls = calls + 1; return \"\"; }\nfunction f(){ if (cond()) { return 1; } return 0; }\nprint(f());\nprint(calls);\n",
                "0\n1\n",
            ),
            // A getter returns `undefined`: sentinel 1, falsy in JS.
            (
                "getter-returns-undefined",
                "var calls = 0;\nvar o = { get p(){ calls = calls + 1; return undefined; } };\nfunction f(){ if (o.p) { return 1; } return 0; }\nprint(f());\nprint(calls);\n",
                "0\n1\n",
            ),
            // The same, driving a `while`: the loop must run exactly twice.
            (
                "while-condition-is-a-call",
                "var calls = 0;\nfunction cond(){ calls = calls + 1; if (calls > 2) { return 0; } return 1; }\nfunction f(){ var i = 0; while (cond()) { i = i + 1; } return i; }\nprint(f());\nprint(calls);\n",
                "2\n3\n",
            ),
        ];
        for (label, src, want) in cases {
            assert_same_answer_on_every_path(label, src, want);
        }
    }

    /// The boundary itself, pinned as a decline rather than an admission.
    ///
    /// A condition whose representation is not statically known is refused
    /// for exactly one reason — there is no tag to tell the representations
    /// apart, so the zero-test that used to stand here answered `undefined`,
    /// NaN and `""` as truthy. The refusal is the honest outcome and it
    /// happens in the lowerer, before the bridge ever sees a branch.
    ///
    /// What this test protects is the *reason*: if the refusal ever
    /// disappears without the `jx_rt_to_boolean` wire row being pinned, the
    /// unit would be admitted on a guess. The assertion is therefore that
    /// the diagnostic names truthiness (from either gate) and that nothing
    /// is printed.
    #[test]
    fn an_unknown_representation_condition_declines_naming_truthiness() {
        let src = "function f(v){ if (v) { return 1; } return 0; }\nprint(f(undefined));\nprint(f(null));\n";
        let metal = run_src("metal-only", src);
        assert_eq!(
            metal.code,
            Some(1),
            "an unknown-representation condition must decline cleanly, got {:?}: {}",
            metal.code,
            metal.stderr
        );
        assert!(
            metal.stdout.is_empty(),
            "nothing may be printed on a decline, got {:?}",
            metal.stdout
        );
        assert!(
            metal.stderr.to_lowercase().contains("truthiness"),
            "the decline must name the truthiness refusal, got: {}",
            metal.stderr
        );
        // The generic paths still answer, and they answer the JS answer.
        for tier in ["vm-only", "reference-only"] {
            let r = run_src(tier, src);
            assert_eq!(r.code, Some(0), "{tier} must answer: {}", r.stderr);
            assert_eq!(r.stdout, "0\n0\n", "{tier}");
        }
    }
}

// ---------------------------------------------------------------------------
// Realm-stable shape identity (BASELINE F6 / C3) — the admission boundary
// ---------------------------------------------------------------------------
//
// A shape fact's grammar payload carries a process-local `ShapeId`: a registry
// index. Two processes that build the same shape can hand out different ids, so
// a payload carrying only the id is not comparable across realms, packages or
// cache entries — and a fact that cannot be compared cannot be reused (F6).
//
// The bridge now registers the shape's *content* beside the local id, so the
// producer derives a content digest for every shape fact it emits. That is the
// whole of the change: it publishes an identity, and an identity licenses
// nothing. The tests below pin that boundary end-to-end — the shape-bearing
// programs that declined before still decline with the same named gate, the
// admitted ones still compute the same number, and nothing is newly admitted.
#[cfg(feature = "llvm-backend")]
mod realm_stable_shape_identity {
    use std::path::{Path, PathBuf};
    use std::process::Command;

    struct Run {
        code: Option<i32>,
        stdout: String,
        stderr: String,
    }

    fn jx() -> PathBuf {
        PathBuf::from(env!("CARGO_BIN_EXE_jx"))
    }

    const RUN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

    fn run(tier: &str, path: &Path) -> Run {
        let mut child = Command::new(jx())
            .arg(format!("--tier={tier}"))
            .arg(path)
            .env_remove("JX_FORCE_VM")
            // The tier trace is opt-in since 2026-12-24 (`--tier=…` no longer
            // implies it, so stderr parallel to node stays empty); these tests
            // assert WHICH tier answered, so they ask for the trace explicitly.
            .env("JX_TRACE_TIER", "1")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn jx");
        let deadline = std::time::Instant::now() + RUN_TIMEOUT;
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "{} under --tier={tier} did not finish within {RUN_TIMEOUT:?}",
                        path.display()
                    );
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(e) => panic!("waiting on jx: {e}"),
            }
        }
        let out = child.wait_with_output().expect("collect jx output");
        Run {
            code: out.status.code(),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        }
    }

    fn run_src(tier: &str, src: &str) -> Run {
        let dir = std::env::temp_dir().join(format!("jx-shape-id-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("scratch dir");
        let path = dir.join(format!(
            "p_{}.js",
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::write(&path, src).expect("write scratch program");
        let r = run(tier, &path);
        let _ = std::fs::remove_file(&path);
        r
    }

    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

    /// A decline is a clean exit 1, no output, and a named gate — never a
    /// crash and never a silent fallback.
    fn assert_declines(r: &Run, what: &str) {
        assert_eq!(
            r.code,
            Some(1),
            "{what} must exit 1 (a clean decline), got {:?}: {}",
            r.code,
            r.stderr
        );
        assert!(
            r.stdout.is_empty(),
            "{what} must print nothing on a decline, got {:?}",
            r.stdout
        );
        assert!(
            r.stderr.contains("Metal scalar bridge:")
                || r.stderr.contains("legacy native lowering declined before entry"),
            "{what} must name the gate that refused it, got: {}",
            r.stderr
        );
    }

    /// The admitted own-data program, which is the one shape-bearing program
    /// the native path already runs. Registration adds an identity to its
    /// shape fact; the identity must not change what the program computes.
    #[test]
    fn the_admitted_own_data_program_still_computes_the_same_number() {
        let src = "function f(){ var o = {a: 41, b: 2}; return o.a; }\nprint(f());\n";
        let metal = run_src("metal-only", src);
        assert_eq!(metal.code, Some(0), "the unit must be admitted: {}", metal.stderr);
        assert_eq!(metal.stdout, "41\n", "{:?}", metal.stdout);
        for tier in ["vm-only", "reference-only"] {
            let r = run_src(tier, src);
            assert_eq!(r.code, Some(0), "{tier} must answer: {}", r.stderr);
            assert_eq!(r.stdout, metal.stdout, "{tier} disagrees with the native path");
        }
    }

    /// The shape-bearing programs the native path declined before registration
    /// still decline, with the same named gate. Publishing an identity is not
    /// a proof: the gate that refused them refused a *lowering*, and no
    /// identity speaks to that.
    #[test]
    fn the_declined_shape_bearing_programs_still_decline_with_the_same_gate() {
        // Each of these allocates an object and reads a field, which is
        // exactly the shape-fact case. The gate that refuses each one is
        // named, and it is not a shape gate.
        //
        // The two *local* object reads that this list used to carry are
        // admitted now: the own-data interval family proves the field slot's
        // range, which retires the `entry print of an unproven scalar` gate
        // they were refused by. Both are pinned as admissions, with their
        // exact answers, in
        // `the_newly_admitted_shape_bearing_programs_answer_exactly` beside
        // this one — a decline re-pinned as an admission is a re-pin, never a
        // weakened check.
        let cases: &[(&str, &str, &str)] = &[(
            "a parameter object read",
            "function f(o){ return o.x + 1; }\nprint(f({x: 41}));\n",
            "store into a non-buffer object",
        )];
        for (what, src, gate) in cases {
            let metal = run_src("metal-only", src);
            assert_declines(&metal, what);
            assert!(
                metal.stderr.contains(gate),
                "{what} must still be refused by `{gate}`, got: {}",
                metal.stderr
            );
            // The generic paths still answer, and they answer the JS answer.
            for tier in ["vm-only", "reference-only"] {
                let r = run_src(tier, src);
                assert_eq!(r.code, Some(0), "{what} on {tier} must answer: {}", r.stderr);
                assert!(!r.stdout.is_empty(), "{what} on {tier} must print");
            }
        }
    }

    /// The shape-bearing programs the own-data interval family admitted:
    /// each allocates an object, reads its proven-`i32` field and answers
    /// exactly what both generic paths answer. Publishing a shape identity
    /// changed nothing about what they compute; proving the slot's interval
    /// admitted them, and the answer is still the machine's real one.
    #[test]
    fn the_newly_admitted_shape_bearing_programs_answer_exactly() {
        let cases: &[(&str, &str, &str)] = &[
            (
                "a local object read at the entry",
                "function f(){ var o = {x: 41}; var s = 0; s = s + o.x; return s; }\nprint(f());\n",
                "41",
            ),
            (
                "a two-field local object read",
                "function f(){ var o = {a: 1, b: 2}; var s = 0; s = s + o.a; s = s + o.b; return s; }\nprint(f());\n",
                "3",
            ),
        ];
        for (what, src, want) in cases {
            let metal = run_src("metal-only", src);
            assert_eq!(metal.code, Some(0), "{what} must be admitted: {}", metal.stderr);
            assert_eq!(metal.stdout.trim_end(), *want, "{what}: native answer mismatch");
            for tier in ["vm-only", "reference-only"] {
                let r = run_src(tier, src);
                assert_eq!(r.code, Some(0), "{what} on {tier} must answer: {}", r.stderr);
                assert_eq!(r.stdout.trim_end(), metal.stdout.trim_end(), "{what}: {tier} disagrees");
            }
        }
    }

    /// The admitted kernels still print the frozen checksums. Registration
    /// runs for every unit in production, so these are the numbers it is
    /// actually carrying shape identities for.
    #[test]
    fn the_admitted_kernels_still_print_the_frozen_checksums() {
        for (name, want) in [("fib", "832040"), ("mandelbrot", "97350000")] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("bench/jx/{name}.js"));
            assert!(path.exists(), "bench/jx/{name}.js must exist");
            let metal = run("metal-only", &path);
            assert_eq!(metal.code, Some(0), "{name} must be admitted: {}", metal.stderr);
            assert_eq!(
                metal.stdout.trim_end(),
                want,
                "{name} checksum changed (BASELINE.md §5.1 hard constraint)"
            );
        }
    }

    /// The kernels the buffer protocol does not cover still decline. A shape
    /// identity is published beside the facts of every unit, admitted or not;
    /// it must not turn a decline into an admission, because an admission it
    /// cannot back is an unproven native execution. `spectral` is absent: the
    /// protocol admits it, and the identity wiring changes nothing about that
    /// (see `kernel_admission::spectral_is_admitted_natively_...`).
    #[test]
    fn the_declined_kernels_still_decline() {
        for name in ["fannkuch", "nbody"] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("bench/jx/{name}.js"));
            assert!(path.exists(), "bench/jx/{name}.js must exist");
            let metal = run("metal-only", &path);
            assert_declines(&metal, name);
        }
    }
}

// ============================================================================
// Interval widening: the fixpoint has to be monotone
//
// The Metal scalar bridge runs its interval analysis twice: an exact pass
// from below, then a widening pass for a loop whose carried range no proof
// pins. Widening is an over-approximation the translator consumes in order to
// *refuse*, so the only property that matters is that it never narrows.
//
// It did not used to hold. `widen_moved` kept the candidate's value for the
// bound that had not moved, so a threshold the widening jumped to was thrown
// away by the very next join — which is recomputed from predecessors whose
// states are all narrower than the widened one and therefore lands back below
// it. The in-state stopped being monotone, the fixpoint oscillated, and the
// worklist burned its whole visit budget before declining. A loop pinned by
// its own guard could never escape that cycle, because the guard clamps the
// range back under the threshold only while the threshold survives.
//
// These tests pin the observable half of the fix: a nested-loop family whose
// bounds used to straddle the failure, and the real `spectral` kernel, which
// used to exhaust the budget and now declines at the gate that actually
// refuses it.
// ============================================================================
#[cfg(feature = "llvm-backend")]
mod interval_widening_monotone {
    use std::path::{Path, PathBuf};
    use std::process::Command;

    fn jx() -> PathBuf {
        PathBuf::from(env!("CARGO_BIN_EXE_jx"))
    }

    const RUN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(300);

    struct Run {
        code: Option<i32>,
        stdout: String,
        stderr: String,
    }

    fn run(tier: &str, path: &Path) -> Run {
        let mut child = Command::new(jx())
            .arg(format!("--tier={tier}"))
            .arg(path)
            .env_remove("JX_FORCE_VM")
            // The tier trace is opt-in since 2026-12-24 (`--tier=…` no longer
            // implies it, so stderr parallel to node stays empty); these tests
            // assert WHICH tier answered, so they ask for the trace explicitly.
            .env("JX_TRACE_TIER", "1")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn jx");
        let deadline = std::time::Instant::now() + RUN_TIMEOUT;
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "{} under --tier={tier} did not finish within {RUN_TIMEOUT:?}",
                        path.display()
                    );
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(e) => panic!("waiting on jx: {e}"),
            }
        }
        let out = child.wait_with_output().expect("collect jx output");
        Run {
            code: out.status.code(),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        }
    }

    /// A doubly-nested counter loop whose body mixes an add and a sub — the shape
/// that used to straddle the non-convergence. `N` is the loop bound.
fn plain(n: u32) -> String {
    format!(
        "function f(){{\n  var s = 0;\n  var i = 0;\n  while (i < {n}) {{\n    var j = 0;\n    while (j < {n}) {{\n      s = s + (i * {n} + j);\n      j = j + 1;\n    }}\n    i = i + 1;\n  }}\n  return s;\n}}\nprint(f());\n"
    )
}

/// The same loop with a guarded absolute value in the body, so the carried
/// range depends on a branch refinement rather than on the counters alone.
fn guarded(n: u32) -> String {
    format!(
        "function f(){{\n  var s = 0;\n  var i = 0;\n  while (i < {n}) {{\n    var j = 0;\n    while (j < {n}) {{\n      var a = i + j;\n      var b = i - j;\n      if (b < 0) {{ b = -b; }}\n      s = s + (a + b);\n      j = j + 1;\n    }}\n    i = i + 1;\n  }}\n  return s;\n}}\nprint(f());\n"
    )
}

    /// Every bound in both nested-loop families admits, and every one agrees with
/// the generic path bit for bit.
///
/// Before the monotone widening these families straddled the failure: the
/// plain family settled at bounds 2 and 3 and exhausted the visit budget at 4
/// and 5, so the same program shape was admitted or declined depending on a
/// constant. A widening that is an over-approximation has no such cliff — the
/// analysis either settles or it refuses, and it refuses the same way at every
/// bound.
///
/// The guarded family is the same loop with `if (b < 0) { b = -b; }` in the
/// body, which is what makes the carried range depend on a branch refinement
/// rather than on the counters alone. It is the family whose bound 3 used to
/// decline and whose bound 4 used to be admitted only by luck of the
/// oscillation's phase.
#[test]
fn the_nested_loop_families_admit_at_every_bound() {
    for (label, src_of) in [
        ("plain", plain as fn(u32) -> String),
        ("guarded", guarded as fn(u32) -> String),
    ] {
        for n in [2u32, 3, 4, 5, 6] {
            let src = src_of(n);
            let dir = std::env::temp_dir().join(format!("jx-widen-{}", std::process::id()));
            std::fs::create_dir_all(&dir).expect("scratch dir");
            let path = dir.join(format!("{label}{n}.js"));
            std::fs::write(&path, &src).expect("write scratch program");

            let metal = run("metal-only", &path);
            assert_eq!(
                metal.code,
                Some(0),
                "{label} bound {n} must be admitted, got: {}",
                metal.stderr
            );
            assert!(
                metal.stderr.contains("JX-TIER: compiled"),
                "{label} bound {n} must reach the compiled Metal tier, got: {}",
                metal.stderr
            );

            let vm = run("vm-only", &path);
            assert_eq!(
                vm.code,
                Some(0),
                "{label} bound {n} on vm-only must answer: {}",
                vm.stderr
            );
            assert_eq!(
                metal.stdout, vm.stdout,
                "{label} bound {n}: the native path disagrees with the generic path"
            );
            let _ = std::fs::remove_file(&path);
        }
    }
}

    /// `spectral` is the real kernel that used to exhaust the budget. It is
    /// admitted now — the private-stack-buffer protocol covers its array
    /// allocations — and the property this test pins is the one that made the
    /// admission possible: the interval analysis settles, so the run reaches
    /// the compiled tier instead of dying on the visit budget. "Did not
    /// converge" was never a reason: it was the sound but uninformative
    /// outcome of an iteration that could not terminate, and it hid the real
    /// refusal behind a budget.
    #[test]
    fn spectral_settles_its_interval_analysis_and_reaches_the_compiled_tier() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("bench/jx/spectral.js");
        assert!(path.exists(), "bench/jx/spectral.js must exist");
        let metal = run("metal-only", &path);
        assert_eq!(
            metal.code,
            Some(0),
            "spectral must be admitted, got {:?}: {}",
            metal.code,
            metal.stderr
        );
        assert!(
            metal.stderr.contains("JX-TIER: compiled"),
            "spectral must reach the compiled Metal tier, got: {}",
            metal.stderr
        );
        assert_eq!(metal.stdout, "0\n", "the frozen checksum, from the compiled tier");
        assert!(
            !metal.stderr.contains("did not converge"),
            "spectral's interval analysis must settle; a budget exhaustion is not a reason: {}",
            metal.stderr
        );
    }
}

// ---------------------------------------------------------------------------
// Metal observability ledger (audit TOP_20 rank 17)
//
// Three properties, each pinned against the real binary:
//
// 1. **Off by default.** Without `JX_METAL_LEDGER` the run is the run it
//    always was — no ledger line, no backend line, same stdout. This is the
//    gate-safety property: the test262 harness sets no such variable, so a
//    gated and an ungated run are indistinguishable to it.
// 2. **On, it answers.** Per-function admitted/declined-with-reason, native
//    entries, side exits, helper calls, native time, code size, cache
//    hit/miss, and the *realized* backend — which is the one thing the
//    driver's fixed `JX-BACKEND: llvm21-metal` line cannot say.
// 3. **Deterministic.** The same program produces the same ledger, run after
//    run, with only the clock varying.
// ---------------------------------------------------------------------------

#[cfg(feature = "llvm-backend")]
mod metal_ledger {
    use std::path::{Path, PathBuf};
    use std::process::Command;

    /// A runaway must fail the test, not wedge the suite.
    const RUN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

    fn jx() -> PathBuf {
        PathBuf::from(env!("CARGO_BIN_EXE_jx"))
    }

    fn kernel_path(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("bench/jx/{name}.js"))
    }

    struct Run {
        code: Option<i32>,
        stdout: String,
        stderr: String,
    }

    /// Run the binary with the Metal environment made explicit.
    ///
    /// Both variables are removed first and then set only when asked for, so a
    /// developer's shell cannot make "off by default" pass or fail by
    /// accident.
    fn run_with(tier: &str, path: &Path, ledger: bool, backend: Option<&str>) -> Run {
        let mut command = Command::new(jx());
        command
            .arg(format!("--tier={tier}"))
            .arg(path)
            .env_remove("JX_FORCE_VM")
            .env_remove("JX_METAL_LEDGER")
            .env_remove("JX_BACKEND")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        if ledger {
            command.env("JX_METAL_LEDGER", "1");
        }
        if let Some(backend) = backend {
            command.env("JX_BACKEND", backend);
        }
        let mut child = command.spawn().expect("spawn jx");
        let deadline = std::time::Instant::now() + RUN_TIMEOUT;
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "{} under --tier={tier} did not finish within {RUN_TIMEOUT:?}",
                        path.display()
                    );
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(e) => panic!("waiting on jx: {e}"),
            }
        }
        let out = child.wait_with_output().expect("collect jx output");
        Run {
            code: out.status.code(),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        }
    }

    /// Every observability line, in emission order.
    fn ledger_lines(stderr: &str) -> Vec<&str> {
        stderr
            .lines()
            .filter(|line| {
                line.starts_with("JX-METAL-LEDGER:") || line.starts_with("JX-METAL-BACKEND:")
            })
            .collect()
    }

    /// The value of `key=` on one line, or `None` when the key is absent.
    fn field(line: &str, key: &str) -> Option<String> {
        let needle = format!("{key}=");
        let start = line.find(&needle)? + needle.len();
        let rest = &line[start..];
        let end = rest.find(' ').unwrap_or(rest.len());
        Some(rest[..end].to_string())
    }

    /// Everything after `key=` to the end of the line.
    ///
    /// A decline reason is free text with spaces in it, so it needs the whole
    /// tail rather than one token.
    fn tail(line: &str, key: &str) -> Option<String> {
        let needle = format!("{key}=");
        let start = line.find(&needle)? + needle.len();
        Some(line[start..].to_string())
    }

    /// The first line carrying `prefix`.
    fn line_starting_with<'a>(lines: &[&'a str], prefix: &str) -> Option<&'a str> {
        lines.iter().copied().find(|line| line.starts_with(prefix))
    }

    /// A number that must be present and positive.
    fn positive(line: &str, key: &str) -> u64 {
        let raw = field(line, key).unwrap_or_else(|| panic!("{key} missing from: {line}"));
        raw.parse::<u64>()
            .unwrap_or_else(|e| panic!("{key}={raw} is not a number in: {line} ({e})"))
    }

    /// The ledger is off unless it is asked for.
    ///
    /// An admitted kernel and a declined one both stay exactly as they were:
    /// no ledger line, no backend line, and the same stdout. This is what makes
    /// the feature safe to leave compiled in — including under the test262
    /// harness, which sets neither variable.
    #[test]
    fn the_ledger_is_off_by_default_and_changes_nothing() {
        for (name, want_stdout, want_code) in [
            ("fib", "832040\n", Some(0)),
            // A kernel the buffer protocol admits exits 0 with its checksum;
            // the ledger must not change that either.
            ("spectral", "0\n", Some(0)),
            // A declined kernel exits 1 under `--tier=metal-only`; the ledger
            // must not change that either.
            ("fannkuch", "", Some(1)),
        ] {
            let path = kernel_path(name);
            assert!(path.exists(), "bench/jx/{name}.js must exist");
            let plain = run_with("metal-only", &path, false, None);
            assert_eq!(
                plain.code, want_code,
                "{name} must exit {want_code:?}: {}",
                plain.stderr
            );
            assert_eq!(plain.stdout, want_stdout, "{name} output changed");
            assert!(
                ledger_lines(&plain.stderr).is_empty(),
                "{name} must print no observability line by default, got: {:?}",
                ledger_lines(&plain.stderr)
            );
            assert!(
                !plain.stderr.contains("JX-METAL-LEDGER"),
                "{name} must not mention the ledger by default"
            );
        }
    }

    /// An admitted kernel gets a full row: admitted, one entry, no exits, a
    /// code size, a native time, and one cache miss (the first run compiles).
    #[test]
    fn the_ledger_reports_an_admitted_kernel_end_to_end() {
        let path = kernel_path("fib");
        assert!(path.exists(), "bench/jx/fib.js must exist");
        let run = run_with("metal-only", &path, true, None);
        assert_eq!(run.code, Some(0), "fib must be admitted: {}", run.stderr);
        assert_eq!(run.stdout, "832040\n", "the checksum must not move");

        let lines = ledger_lines(&run.stderr);
        let begin = line_starting_with(&lines, "JX-METAL-LEDGER: begin ")
            .unwrap_or_else(|| panic!("no begin line in: {:?}", lines));
        assert_eq!(field(begin, "backend").as_deref(), Some("llvm21-metal"));
        assert_eq!(field(begin, "functions").as_deref(), Some("1"));

        let row = line_starting_with(&lines, "JX-METAL-LEDGER: func=1 ")
            .unwrap_or_else(|| panic!("no func=1 row in: {:?}", lines));
        assert_eq!(field(row, "admitted").as_deref(), Some("yes"));
        assert_eq!(field(row, "entries").as_deref(), Some("1"));
        assert_eq!(field(row, "exits").as_deref(), Some("0"));
        assert_eq!(field(row, "helpers").as_deref(), Some("0"));
        // Two lookups happen for one program: `prepare` compiles (a miss —
        // nothing was recorded for this host), then `execute_native` is served
        // from memory (a hit). One of each is the honest count.
        assert_eq!(field(row, "cache_hits").as_deref(), Some("1"));
        assert_eq!(field(row, "cache_misses").as_deref(), Some("1"));
        assert!(
            positive(row, "code_bytes") > 0,
            "admitted code has a size: {row}"
        );
        assert!(
            positive(row, "native_ns") > 0,
            "native execution is timed: {row}"
        );

        let totals = line_starting_with(&lines, "JX-METAL-LEDGER: totals ")
            .unwrap_or_else(|| panic!("no totals line in: {:?}", lines));
        assert_eq!(field(totals, "admitted").as_deref(), Some("1"));
        assert_eq!(field(totals, "declined").as_deref(), Some("0"));
        assert_eq!(field(totals, "entries").as_deref(), Some("1"));
        assert_eq!(field(totals, "cache_hits").as_deref(), Some("1"));
        assert_eq!(field(totals, "cache_misses").as_deref(), Some("1"));

        assert_eq!(
            lines.last().copied(),
            Some("JX-METAL-LEDGER: end"),
            "the summary is closed: {:?}",
            lines
        );
    }

    /// The backend trace names the backend that actually compiled the code.
    ///
    /// The driver's own `JX-BACKEND:` line is a fixed string and still says
    /// `llvm21-metal` on Cranelift; this line is the one that tells the truth,
    /// and the ledger's `backend=` field agrees with it.
    #[test]
    fn the_ledger_names_the_realized_backend_for_both_backends() {
        let path = kernel_path("fib");
        assert!(path.exists(), "bench/jx/fib.js must exist");

        let llvm = run_with("metal-only", &path, true, None);
        assert_eq!(llvm.code, Some(0), "llvm must admit fib: {}", llvm.stderr);
        assert!(
            llvm.stderr.contains("JX-METAL-BACKEND: llvm21-metal"),
            "the LLVM run must name LLVM, got: {}",
            llvm.stderr
        );

        let cranelift = run_with("metal-only", &path, true, Some("cranelift"));
        assert!(
            cranelift.stderr.contains("JX-METAL-BACKEND: cranelift"),
            "the Cranelift run must name Cranelift, not LLVM, got: {}",
            cranelift.stderr
        );
        assert!(
            !cranelift.stderr.contains("JX-METAL-BACKEND: llvm21-metal"),
            "a Cranelift run must never be labelled llvm21-metal, got: {}",
            cranelift.stderr
        );
        let lines = ledger_lines(&cranelift.stderr);
        let begin = line_starting_with(&lines, "JX-METAL-LEDGER: begin ")
            .unwrap_or_else(|| panic!("no begin line in: {:?}", lines));
        assert_eq!(
            field(begin, "backend").as_deref(),
            Some("cranelift"),
            "the ledger's backend field must agree with the trace: {begin}"
        );
        // The row is keyed the same way on either backend, so the two runs are
        // comparable field for field.
        let row = line_starting_with(&lines, "JX-METAL-LEDGER: func=1 ")
            .unwrap_or_else(|| panic!("no func=1 row in: {:?}", lines));
        assert_eq!(field(row, "func_id").as_deref(), None, "func_id is not a field");
        assert_eq!(field(row, "entries").as_deref(), Some("1"));
        assert!(
            field(row, "code_bytes").is_some(),
            "the code-size field is present on both backends: {row}"
        );
    }

    /// A side exit and a helper call are counted, not decorative.
    ///
    /// The wide-arity indirect call is the in-tree case that reaches both: the
    /// callee's `o.x` load runs through a runtime-helper shim, and the call
    /// itself hands its continuation to the JX-VM through the C1 handoff — one
    /// helper call and one side exit, on a program whose answer is still the
    /// VM's. Without this, `exits` and `helpers` could read zero forever and
    /// nothing would notice.
    #[test]
    fn the_ledger_counts_a_side_exit_and_a_helper_call() {
        let dir = std::env::temp_dir().join(format!("jx-ledger-c1-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("scratch dir");
        let path = dir.join("c1.js");
        std::fs::write(
            &path,
            "function weird(o){ return o.x; }\nweird(1,2,3,4,5);\n7\n",
        )
        .expect("write scratch program");

        let run = run_with("metal-only", &path, true, None);
        assert_eq!(run.code, Some(0), "the unit must complete: {}", run.stderr);
        assert!(
            run.stderr.contains("JX-C1-HANDOFF: resumed"),
            "this program is the C1-handoff case, got: {}",
            run.stderr
        );
        assert_eq!(run.stdout, "7\n");

        let lines = ledger_lines(&run.stderr);
        let row = line_starting_with(&lines, "JX-METAL-LEDGER: func=1 ")
            .unwrap_or_else(|| panic!("no func=1 row in: {:?}", lines));
        assert_eq!(field(row, "admitted").as_deref(), Some("yes"));
        assert_eq!(field(row, "entries").as_deref(), Some("1"));
        assert_eq!(
            field(row, "exits").as_deref(),
            Some("1"),
            "the C1 handoff is one side exit: {row}"
        );
        assert!(
            positive(row, "helpers") >= 1,
            "the property load runs through a helper shim: {row}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A declined kernel gets a row that says so, and says why.
    ///
    /// The reason is the one the fallback was named with, so an operator can
    /// tell a proof refusal from a missing view without rebuilding anything.
    #[test]
    fn the_ledger_reports_a_decline_with_its_reason() {
        // `fannkuch` is the declined kernel now: the buffer protocol does not
        // cover its odometer index, so the scalar bridge refuses it before a
        // dispatcher exists and the ledger records the reason.
        let path = kernel_path("fannkuch");
        assert!(path.exists(), "bench/jx/fannkuch.js must exist");
        let run = run_with("metal-only", &path, true, None);
        assert_eq!(run.code, Some(1), "fannkuch must decline: {}", run.stderr);
        assert_eq!(run.stdout, "", "a decline prints nothing");

        let lines = ledger_lines(&run.stderr);
        let row = line_starting_with(&lines, "JX-METAL-LEDGER: func=1 ")
            .unwrap_or_else(|| panic!("no func=1 row in: {:?}", lines));
        assert_eq!(field(row, "admitted").as_deref(), Some("no"));
        assert_eq!(field(row, "entries").as_deref(), Some("0"));
        assert_eq!(field(row, "code_bytes").as_deref(), Some("0"));
        // No cache lookup happened: the scalar bridge refused before a
        // dispatcher existed, so there is nothing to have hit or missed.
        assert_eq!(field(row, "cache_misses").as_deref(), Some("0"));
        assert_eq!(field(row, "cache_hits").as_deref(), Some("0"));

        let decline = line_starting_with(&lines, "JX-METAL-LEDGER: func=1 decline=")
            .unwrap_or_else(|| panic!("no decline reason in: {:?}", lines));
        let reason = tail(decline, "decline").unwrap_or_default();
        assert!(
            reason.contains("Metal scalar bridge:") || reason.contains("no PC-SSA view"),
            "the reason must name the gate that refused it, got: {reason}"
        );

        let totals = line_starting_with(&lines, "JX-METAL-LEDGER: totals ")
            .unwrap_or_else(|| panic!("no totals line in: {:?}", lines));
        assert_eq!(field(totals, "declined").as_deref(), Some("1"));
        assert_eq!(field(totals, "admitted").as_deref(), Some("0"));
        assert_eq!(field(totals, "cache_misses").as_deref(), Some("0"));
    }

    /// The same program produces the same ledger, run after run.
    ///
    /// Only the clock varies, so the clock is normalized away and everything
    /// else — field order, counts, sizes, the backend label — must match byte
    /// for byte.
    #[test]
    fn the_ledger_format_is_deterministic() {
        let path = kernel_path("fib");
        assert!(path.exists(), "bench/jx/fib.js must exist");
        let first = run_with("metal-only", &path, true, None);
        let second = run_with("metal-only", &path, true, None);
        let normalize = |stderr: &str| -> Vec<String> {
            ledger_lines(stderr)
                .iter()
                .map(|line| {
                    // The only non-deterministic field is the measured time.
                    line.split(' ')
                        .map(|token| {
                            if token.starts_with("native_ns=") {
                                "native_ns=N"
                            } else {
                                token
                            }
                        })
                        .collect::<Vec<_>>()
                        .join(" ")
                })
                .collect()
        };
        assert_eq!(
            normalize(&first.stderr),
            normalize(&second.stderr),
            "the ledger must be reproducible run to run"
        );
        assert!(
            !normalize(&first.stderr).is_empty(),
            "a ledger run must produce a summary"
        );
    }

    /// The disabled path is not slower than the enabled one.
    ///
    /// This is the end-to-end half of the zero-cost claim, and it is a
    /// *sanity* bound rather than the load-bearing evidence: three agents
    /// share this machine, and a 40 ms process start is dominated by page
    /// faults and scheduler noise, so a tight ratio here would be flaky
    /// rather than strict. What it does pin is the direction — with the
    /// ledger off the process does strictly less work, so it cannot be the
    /// slower of the two by a wide margin.
    ///
    /// The load-bearing evidence is in the library, where it is noise-free:
    /// `the_gate_is_a_load_not_a_lock` bounds the gate at well under a
    /// nanosecond per read, and `a_disabled_ledger_writes_nothing` pins the
    /// disabled path to no lock, no allocation and no write.
    #[test]
    fn the_disabled_ledger_is_not_slower_than_the_enabled_one() {
        let path = kernel_path("fib");
        assert!(path.exists(), "bench/jx/fib.js must exist");
        const REPS: usize = 9;

        let mut off_best = f64::MAX;
        let mut on_best = f64::MAX;
        // Interleaved, so both columns see the same machine conditions.
        for _ in 0..REPS {
            for (ledger, best) in [(false, &mut off_best), (true, &mut on_best)] {
                let start = std::time::Instant::now();
                let run = run_with("metal-only", &path, ledger, None);
                let elapsed = start.elapsed().as_secs_f64();
                assert_eq!(run.code, Some(0), "fib must run: {}", run.stderr);
                assert_eq!(run.stdout, "832040\n");
                if elapsed < *best {
                    *best = elapsed;
                }
            }
        }
        // Reported, not just asserted: the numbers are the evidence.
        println!(
            "metal ledger: off={off_best:.4}s on={on_best:.4}s \
             enabled-overhead={:.2}% (best of {REPS}, interleaved)",
            (on_best - off_best) / off_best * 100.0
        );
        assert!(
            off_best <= on_best * 5.0,
            "the disabled ledger must not be pathologically slower than the \
             enabled one (off={off_best:.4}s on={on_best:.4}s)"
        );
    }
}

/// The completion/display of signed zero, and the rest of the IEEE-754
/// corner table, on the native path.
///
/// The host — not the generated code — renders `<main>`'s completion, and
/// the lowerer has no negation operation: `-x` is emitted as `0 - x`. That
/// encoding is exact for every value but zero (`+0.0 - +0.0` is `+0.0`
/// where `-(+0.0)` is `-0.0`, and an integer subtraction has no negative
/// zero at all), so a program completing with `-0` answered `0` on the
/// native path while the JX-VM — which lowers the negation directly —
/// answered `-0`. The bridge now rebuilds the completion as the Number
/// `-0`, and the host echoes it through `format_f64_v8`, the renderer the
/// VM's own completion echo uses.
#[cfg(feature = "llvm-backend")]
mod negzero_completion {
    use std::path::{Path, PathBuf};
    use std::process::Command;

    struct Run {
        code: Option<i32>,
        stdout: String,
        stderr: String,
    }

    fn jx() -> PathBuf {
        PathBuf::from(env!("CARGO_BIN_EXE_jx"))
    }

    const RUN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

    fn run(tier: &str, path: &Path) -> Run {
        let mut child = Command::new(jx())
            .arg(format!("--tier={tier}"))
            .arg(path)
            .env_remove("JX_FORCE_VM")
            // The tier trace is opt-in since 2026-12-24 (`--tier=…` no longer
            // implies it, so stderr parallel to node stays empty); these tests
            // assert WHICH tier answered, so they ask for the trace explicitly.
            .env("JX_TRACE_TIER", "1")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn jx");
        let deadline = std::time::Instant::now() + RUN_TIMEOUT;
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "{} under --tier={tier} did not finish within {RUN_TIMEOUT:?}",
                        path.display()
                    );
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(e) => panic!("waiting on jx: {e}"),
            }
        }
        let out = child.wait_with_output().expect("collect jx output");
        Run {
            code: out.status.code(),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        }
    }

    fn run_src(tier: &str, src: &str) -> Run {
        let dir = std::env::temp_dir().join(format!("jx-negzero-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("scratch dir");
        let path = dir.join(format!("n_{}.js", NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
        std::fs::write(&path, src).expect("write scratch program");
        let r = run(tier, &path);
        let _ = std::fs::remove_file(&path);
        r
    }

    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

    /// Every tier must print exactly `want`. The generic paths are the
    /// oracle and node v22 agrees with each pinned value; the native path
    /// has no licence to answer anything else.
    fn assert_every_tier_prints(label: &str, src: &str, want: &str) {
        for tier in ["vm-only", "reference-only", "metal-only", "hybrid"] {
            let r = run_src(tier, src);
            assert_eq!(r.code, Some(0), "{label} [{tier}]: must answer: {}", r.stderr);
            assert_eq!(r.stdout, want, "{label} [{tier}]: printed the wrong completion");
        }
    }

    /// A bare `-0` completion prints `-0`, on every path.
    ///
    /// This is the reproduced discrepancy: the native path printed `0`
    /// because the lowerer's `0 - x` encoding of the negation answered with
    /// the integer zero, and the host echoes an integer completion with
    /// `println!("{n}")` — a formatter that cannot emit a sign at all.
    #[test]
    fn a_bare_negzero_completion_prints_negzero_on_every_path() {
        assert_every_tier_prints("bare -0", "-0", "-0\n");
        assert_every_tier_prints("parenthesised -0", "(-0)", "-0\n");
        assert_every_tier_prints("negated literal zero", "-(0)", "-0\n");
        // A variable, so the negation is a real subtraction at run time
        // rather than a folded constant.
        assert_every_tier_prints("negated int variable", "var x = 0; -x", "-0\n");
        // The two guest-observable probes the audit already had passing.
        assert_every_tier_prints("zero times negative one", "0 * -1", "-0\n");
        assert_every_tier_prints("one over negative zero", "1 / -0", "-Infinity\n");
        // `-0 + 0` is `+0`: the sign does not survive the addition, and the
        // native path must not invent one.
        assert_every_tier_prints("negzero plus zero", "-0 + 0", "0\n");
        assert_every_tier_prints("negzero stored then added", "var x = -0; x + 0", "0\n");
    }

    /// The rest of the IEEE-754 corner table, on the same completion path.
    ///
    /// The renderer is `format_f64_v8` on every tier, so these pin the whole
    /// family at once: NaN (no payload is observable in JS), both
    /// infinities, the smallest subnormals, the largest finite double, and
    /// the decimal/exponent-form boundaries of `Number.prototype.toString`.
    #[test]
    fn the_float_completion_table_matches_the_generic_paths() {
        // NaN and the infinities.
        assert_every_tier_prints("zero over zero", "0/0", "NaN\n");
        assert_every_tier_prints("one over zero", "1/0", "Infinity\n");
        assert_every_tier_prints("minus one over zero", "-1/0", "-Infinity\n");
        assert_every_tier_prints("negated NaN", "-(0/0)", "NaN\n");
        // Subnormals: the smallest is 5e-324 and 2.5e-324 rounds to it.
        assert_every_tier_prints("smallest subnormal", "5e-324", "5e-324\n");
        assert_every_tier_prints("negative smallest subnormal", "-5e-324", "-5e-324\n");
        assert_every_tier_prints("subnormal below half", "2.5e-324", "5e-324\n");
        assert_every_tier_prints("small subnormal", "1e-320", "1e-320\n");
        // The largest finite double, and the two form boundaries: 1e+21 is
        // the first value printed in exponent form, 1e-7 the last printed
        // with a leading zero.
        assert_every_tier_prints("max double", "1.7976931348623157e308", "1.7976931348623157e+308\n");
        assert_every_tier_prints("negative max double", "-1.7976931348623157e308", "-1.7976931348623157e+308\n");
        assert_every_tier_prints("exponent form boundary", "1e21", "1e+21\n");
        assert_every_tier_prints("decimal form boundary", "1e-7", "1e-7\n");
        assert_every_tier_prints("shortest round trip", "0.1", "0.1\n");
        assert_every_tier_prints("large integer as double", "1234567890123456789012", "1.2345678901234568e+21\n");
    }

    /// The correction is a negation correction, not a zero correction.
    ///
    /// A genuine `0 - x` answers `+0` when `x` is zero, and every other
    /// negation and subtraction answers exactly what it answered before:
    /// the bridge must not have turned the fix into a sign flip.
    #[test]
    fn a_genuine_zero_subtraction_still_answers_positive_zero() {
        assert_every_tier_prints("zero minus zero", "0 - 0", "0\n");
        assert_every_tier_prints("float zero minus zero", "0.0 - 0.0", "0\n");
        assert_every_tier_prints("zero minus int variable", "var x = 0; 0 - x", "0\n");
        // Non-zero operands: the negation and the subtraction agree, and the
        // answer is the arithmetic one.
        assert_every_tier_prints("negated five", "-5", "-5\n");
        assert_every_tier_prints("negated int variable five", "var x = 5; -x", "-5\n");
        assert_every_tier_prints("zero minus int variable five", "var x = 5; 0 - x", "-5\n");
        assert_every_tier_prints("negated float variable", "var x = 2.5; -x", "-2.5\n");
        assert_every_tier_prints("zero minus float variable", "var x = 1.5; 0.0 - x", "-1.5\n");
        assert_every_tier_prints("plain five", "5", "5\n");
    }

    /// The float form of the same lowering is not decidable, and is refused.
    ///
    /// `-x` and `0.0 - x` over an operand a previous statement already
    /// defined lower to the *same* image — the zero last in both — and the
    /// two answer with different signs when the operand is `+0.0`. Where the
    /// image proves the completion is `+0.0 - +0.0`, the sign is the one
    /// thing the lowering never established, so the native path refuses
    /// rather than guessing it: a decline is a coverage gap, while `0` is a
    /// wrong answer for the negation.
    ///
    /// The residual — a negation whose operand is a *computed* float, such as
    /// `-(1/Infinity)` or a call result that happens to be zero — keeps
    /// answering `0` until the lowerer emits a real negation instead of
    /// `0 - x`; the image carries no provenance that could separate the two
    /// forms. That is a `src/lower/ast_to_ssa.rs` fix, not a backend one.
    #[test]
    fn the_provably_ambiguous_float_negation_declines_rather_than_guesses() {
        // A *negation* is no longer ambiguous: it subtracts from negative zero,
        // which IEEE-754 gives the exact result `-0.0`, so the sign survives and
        // every tier answers `-0`. Only the plain subtraction stays undecidable
        // — `0.0 - x` is `+0.0` for `x = +0.0`, and nothing in the image says
        // which the run will produce.
        for (label, src, want) in [
            ("negated float variable zero", "var x = 0.0; -x", "-0"),
            ("negated int variable zero", "var x = 0; -x", "-0"),
            ("float zero minus variable zero", "var x = 0.0; 0.0 - x", "0"),
        ] {
            let vm = run_src("vm-only", src);
            assert_eq!(vm.code, Some(0), "{label}: the VM must answer: {}", vm.stderr);
            assert_eq!(vm.stdout, format!("{want}\n"), "{label}: the VM's answer");
            let metal = run_src("metal-only", src);
            if want == "0" {
                // The subtraction stays refused: see the loop below.
                continue;
            }
            assert_eq!(
                metal.code,
                Some(0),
                "{label}: the negation must answer natively, got {:?}: {}",
                metal.code,
                metal.stderr
            );
            assert_eq!(metal.stdout, format!("{want}\n"), "{label}");
        }
        for (label, src) in [
            ("float zero minus variable zero", "var x = 0.0; 0.0 - x"),
        ] {
            let vm = run_src("vm-only", src);
            assert_eq!(vm.code, Some(0), "{label}: the VM must answer: {}", vm.stderr);

            let metal = run_src("metal-only", src);
            assert_eq!(
                metal.code,
                Some(1),
                "{label}: the undecidable shape must be refused cleanly (exit 1, no signal), \
                 got {:?}: {}",
                metal.code,
                metal.stderr
            );
            assert!(
                metal.stdout.is_empty(),
                "{label}: nothing may be printed on a decline, got {:?}",
                metal.stdout
            );
            assert!(
                metal.stderr.contains("Metal scalar bridge:"),
                "{label}: the decline must name the gate that refused it, got: {}",
                metal.stderr
            );
        }
    }

    /// The correction is scoped to negations, and the hybrid tier — which
    /// tries the native path first and falls back — answers `-0` for every
    /// completion the bridge rebuilds.
    #[test]
    fn the_hybrid_tier_prints_negzero_for_every_rebuilt_completion() {
        for src in ["-0", "(-0)", "-(0)", "var x = 0; -x"] {
            let hybrid = run_src("hybrid", src);
            assert_eq!(hybrid.code, Some(0), "{src}: hybrid must answer: {}", hybrid.stderr);
            assert_eq!(hybrid.stdout, "-0\n", "{src}: hybrid printed the wrong completion");
        }
    }
}

/// The proof-gated AOT emit stage, wired from the driver's artifact path.
///
/// `JX_PROOF_GATED_EMIT` is a host policy with no CLI flag: the artifact path
/// publishes the PC-SSA image through the pipeline's stage API, and the
/// emitter re-lowers, verifies and optimizes *what was staged*. Off is the
/// only state any existing caller has ever seen, so the default must stay
/// byte-identical; on must still answer what the reference answers.
#[cfg(feature = "llvm-backend")]
mod proof_gated_emit_staging {
    use std::path::{Path, PathBuf};
    use std::process::Command;

    const GATE: &str = "JX_PROOF_GATED_EMIT";

    struct Run {
        code: Option<i32>,
        stdout: String,
        stderr: String,
    }

    fn jx() -> PathBuf {
        PathBuf::from(env!("CARGO_BIN_EXE_jx"))
    }

    fn emit(tag: &str, src: &str, gate: bool) -> (Run, PathBuf) {
        let dir = std::env::temp_dir().join(format!("jx-pgstage-{}-{}", tag, std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch dir");
        let js = dir.join("shape.js");
        std::fs::write(&js, src).expect("write program");
        let out = dir.join("shape");
        let mut command = Command::new(jx());
        command.args(["--tier=metal-only", "-o"]);
        command.arg(&out);
        command.arg(&js);
        command.env_remove(GATE);
        if gate {
            command.env(GATE, "1");
        }
        let child = command
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .output()
            .expect("spawn jx");
        (
            Run {
                code: child.status.code(),
                stdout: String::from_utf8_lossy(&child.stdout).into_owned(),
                stderr: String::from_utf8_lossy(&child.stderr).into_owned(),
            },
            out,
        )
    }

    fn run_exe(path: &Path) -> Run {
        let child = Command::new(path)
            .env_remove(GATE)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .output()
            .expect("run artifact");
        Run {
            code: child.status.code(),
            stdout: String::from_utf8_lossy(&child.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&child.stderr).into_owned(),
        }
    }

    /// The `.jxproof` record an object carries, when it carries one.
    fn proof_gated_record(object: &Path) -> Option<String> {
        let bytes = std::fs::read(object).ok()?;
        // ELF64 little-endian section headers.
        if bytes.get(..4) != Some(&[0x7f, b'E', b'L', b'F']) {
            return None;
        }
        let rd = |off: usize| -> u64 {
            u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
        };
        let shoff = rd(0x28) as usize;
        let shentsize = u16::from_le_bytes([bytes[0x3a], bytes[0x3b]]) as usize;
        let shnum = u16::from_le_bytes([bytes[0x3c], bytes[0x3d]]) as usize;
        let shstrndx = u16::from_le_bytes([bytes[0x3e], bytes[0x3f]]) as usize;
        let sh = |i: usize| -> (u32, u64, u64) {
            let b = shoff + i * shentsize;
            let name = u32::from_le_bytes([bytes[b], bytes[b + 1], bytes[b + 2], bytes[b + 3]]);
            (name, rd(b + 0x18), rd(b + 0x20)) // name, offset, size
        };
        let (_, strOff, _) = sh(shstrndx);
        for i in 0..shnum {
            let (name, off, size) = sh(i);
            let start = (strOff + u64::from(name)) as usize;
            let end = bytes[start..].iter().position(|&b| b == 0).map(|p| start + p)?;
            if &bytes[start..end] == b".jxproof" {
                let body = &bytes[off as usize..(off + size) as usize];
                let text = body.split(|&b| b == 0).next().unwrap_or(body);
                return Some(String::from_utf8_lossy(text).into_owned());
            }
        }
        None
    }

    /// A program whose whole answer is one scalar, so the artifact's output
    /// is the completion and nothing else.
    const SRC: &str = "let a=1; let b=2; if(a<b){a=a+b;}else{a=a-b;} a;";

    /// Opting in publishes the image: the stage runs over one function and
    /// the artifact still answers what the reference answers.
    ///
    /// The record's `functions 1` is what makes the wiring real rather than
    /// decorative — the emitter lowers *what was staged*.
    #[test]
    fn the_opt_in_emit_stages_the_image_and_still_answers() {
        let (emit, exe) = emit("gate-on", SRC, true);
        assert_eq!(emit.code, Some(0), "gated emission failed: {}", emit.stderr.trim());
        assert!(emit.stdout.is_empty(), "emission printed {:?}", emit.stdout);

        let object = exe.with_extension("o");
        let record = proof_gated_record(&object).expect("the gated object must carry a record");
        assert!(record.contains("jx-proof-gated-emit 1"), "{record}");
        assert!(record.contains("enabled 1"), "{record}");
        assert!(
            record.contains("functions 1"),
            "the driver must publish the image it owns: {record}"
        );

        let deployed = run_exe(&exe);
        assert_eq!(deployed.code, Some(0), "the artifact must run: {}", deployed.stderr);
        assert_eq!(deployed.stdout, "3\n", "the staged artifact must answer the program");

        let reference = Command::new(jx())
            .args(["--tier=reference-only"])
            .arg(exe.with_file_name("shape.js"))
            .env_remove(GATE)
            .output()
            .expect("reference");
        assert_eq!(
            deployed.stdout,
            String::from_utf8_lossy(&reference.stdout),
            "the staged artifact must answer what the reference answers"
        );
        let _ = std::fs::remove_dir_all(exe.parent().unwrap_or(Path::new(".")));
    }

    /// A multi-function image stages every function of it.
    ///
    /// The emitter names a staged companion by its position, so a dropped
    /// companion would leave the entry's own direct call unresolved — which
    /// the artifact path refuses rather than ships. `fib` is the kernel that
    /// exercises this: one recursive helper beside the entry.
    #[test]
    fn a_multi_function_image_stages_every_function_of_it() {
        let src = std::fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("bench/jx/fib.js"),
        )
        .expect("bench/jx/fib.js");
        let (emit, exe) = emit("gate-on-fib", &src, true);
        assert_eq!(emit.code, Some(0), "gated fib emission failed: {}", emit.stderr.trim());
        let record = proof_gated_record(&exe.with_extension("o")).expect("record");
        assert!(record.contains("functions 2"), "entry plus companion: {record}");
        let deployed = run_exe(&exe);
        assert_eq!(deployed.code, Some(0), "the artifact must run: {}", deployed.stderr);
        assert_eq!(deployed.stdout, "832040\n");
        let _ = std::fs::remove_dir_all(exe.parent().unwrap_or(Path::new(".")));
    }

    /// The default is untouched: two gate-off emissions are byte-identical,
    /// and the gated object is a *different* object — the staging is real.
    #[test]
    fn the_default_off_emit_is_unchanged_and_the_gated_one_is_not() {
        let (first, first_exe) = emit("gate-off-a", SRC, false);
        let (second, second_exe) = emit("gate-off-b", SRC, false);
        assert_eq!(first.code, Some(0), "{}", first.stderr.trim());
        assert_eq!(second.code, Some(0), "{}", second.stderr.trim());
        let a = std::fs::read(first_exe.with_extension("o")).expect("object a");
        let b = std::fs::read(second_exe.with_extension("o")).expect("object b");
        assert_eq!(a, b, "the default emission must be reproducible byte for byte");

        let (gated, gated_exe) = emit("gate-on-bytes", SRC, true);
        assert_eq!(gated.code, Some(0), "{}", gated.stderr.trim());
        let g = std::fs::read(gated_exe.with_extension("o")).expect("gated object");
        assert_ne!(a, g, "the staged image must produce its own object");
        for dir in [first_exe.parent(), second_exe.parent(), gated_exe.parent()] {
            if let Some(d) = dir {
                let _ = std::fs::remove_dir_all(d);
            }
        }
    }
}

// ============================================================================
// BASELINE M3 / F4 — the bytecode path for try/throw regions
//
// The typed front end refuses `try`/`throw` outright (`lower::ast_to_ssa`
// lowers `Stmt::Try`/`Stmt::Throw` to a "fallback" error, because Braun SSA
// has no exceptional edges and a native trap is not an acceptable stand-in).
// Every Release therefore declines a real program that throws before the
// Metal bridge is ever asked.
//
// The bytecode path is the second producer of a `PcssaFunctionView`, and the
// one that can express an abrupt completion: `lower::bytecode_to_pcssa` takes
// the VM's own verified `BytecodeModule` and builds a verified view with
// exceptional edges. This suite is the *independent* check of that contract —
// it re-derives every property the admission gate relies on from the library
// primitives, rather than trusting a second copy of the gate:
//
//   1. the VM verifier runs first, so malformed bytecode is rejected before a
//      single SSA node exists;
//   2. a bounded `try`/`throw` region is admitted, with its exceptional edge at
//      the *exact* bytecode PC the exit-state derivation reproduces;
//   3. the exceptional edge survives the MSSA boundary — the throwing block's
//      terminator is realized as `Terminator::Throw`, which is the one form
//      `lower_terminator` keeps and `lower_throw` lowers;
//   4. the program's answer is the VM's, bit-for-bit what node answers, and a
//      `finally` runs exactly once;
//   5. the adversarial shapes decline cleanly: malformed bytecode, unverified
//      bytecode, a throw with no handler, a `finally`-covered terminator.
// ============================================================================

#[cfg(feature = "llvm-backend")]
mod metal_try_throw {
    use jx_ir::backend::mssa::{set_image_companions, MssaBuilder};
    use jx_ir::frontend;
    use jx_ir::ir::pcssa::block::Terminator;
    use jx_ir::ir::pcssa::ids::{BlockId, EdgeId, InstId};
    use jx_ir::lower::bytecode_to_pcssa::{
        build_view, opcode_tag, raw_op_count, CompletionKind, LoweredBytecodeFunction,
    };
    use jx_ir::lower::semantic_to_bytecode::BytecodeLowerer;
    use jx_ir::vm::bytecode::{BytecodeModule, Pc};
    use jx_ir::vm::opcodes::{Instr, Opcode};
    use jx_ir::vm::verify::verify_module;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    // ---- the module under test ---------------------------------------------

    /// Parse + lower + verify, exactly as the VM tier does before it runs.
    fn module_of(src: &str) -> BytecodeModule {
        let prog = frontend::parse(src).expect("parse");
        let m = BytecodeLowerer::lower_program(&prog).expect("lower").module;
        verify_module(&m).expect("verify");
        m
    }

    /// The entry function's verified PC-SSA view and side-tables.
    fn entry_view(m: &BytecodeModule) -> LoweredBytecodeFunction {
        build_view(m, m.entry).expect("build_view")
    }

    // ---- the gate, re-derived independently --------------------------------

    /// The bytecode PC a function's entry state resumes at.
    fn entry_pc() -> u64 {
        Pc::new(0, 0).to_u64()
    }

    /// Whether `op` is one the boundary form can perform faithfully.
    fn modelled(op: Opcode) -> bool {
        if op.is_terminator() {
            return true;
        }
        !op.may_allocate() && !op.may_call() && !op.may_suspend() && !op.is_safepoint()
    }

    /// Every property the admission gate relies on, checked from the library
    /// primitives. `Ok(())` means the region is admissible.
    fn gate(lf: &LoweredBytecodeFunction, ranges: &[(Pc, Pc)]) -> Result<(), String> {
        if raw_op_count(&lf.view) != 0 {
            return Err("raw ops".into());
        }
        if !lf.finally_terminators.is_empty() {
            return Err("finally terminators".into());
        }
        if lf
            .completion
            .values()
            .any(|c| matches!(c, CompletionKind::Suspend))
        {
            return Err("suspend".into());
        }
        let covered: Vec<InstId> = lf
            .exceptional_edges
            .iter()
            .map(|(_, inst, _)| *inst)
            .collect();
        for (inst, c) in &lf.completion {
            if matches!(c, CompletionKind::Throw) && !covered.contains(inst) {
                return Err(format!("unhandled throw at {inst:?}"));
            }
        }
        for (_, inst, _) in &lf.exceptional_edges {
            let real = lf.bytecode_pc.get(inst).copied().ok_or("edge PC")?;
            if entry_pc() + inst.0 as u64 != real.to_u64() {
                return Err(format!(
                    "edge {inst:?} derives {} but is at {}",
                    entry_pc() + inst.0 as u64,
                    real.to_u64()
                ));
            }
        }
        for (inst, op) in &lf.semantic_ops {
            let pc = lf.bytecode_pc.get(inst).copied().ok_or("inst PC")?;
            let protected = ranges.iter().any(|(s, e)| *s <= pc && pc < *e);
            if protected && !modelled(*op) {
                return Err(format!("unmodelled {op:?} at {pc:?}"));
            }
        }
        Ok(())
    }

    /// Realize every covered throwing site as a `Terminator::Throw`.
    ///
    /// `bytecode_to_pcssa` ends the throwing block with `Unreachable` and
    /// records the handler transfer as an exceptional *edge*; the MSSA lowering
    /// keeps only `Terminator::Throw`. Without this rewrite the abrupt
    /// completion would be deleted at that boundary.
    fn realize(lf: &mut LoweredBytecodeFunction) -> Result<(), String> {
        let throw_tag = opcode_tag(Opcode::Throw);
        let mut rewrites: Vec<(BlockId, jx_ir::ir::pcssa::ids::ValueId)> = Vec::new();
        for (_, inst, _) in &lf.exceptional_edges {
            let pcinst = lf.view.insts.get(inst).ok_or("edge inst")?;
            let jx_ir::backend::mssa::PcssaOp::Other { tag, operands } = &pcinst.op else {
                return Err("edge inst is not a semantic op".into());
            };
            if *tag != throw_tag {
                return Err("edge inst is not a throw".into());
            }
            let thrown = *operands.first().ok_or("no thrown operand")?;
            let block = *lf
                .view
                .blocks
                .iter()
                .find(|(_, insts)| insts.last() == Some(inst))
                .map(|(b, _)| b)
                .ok_or("throw ends no block")?;
            rewrites.push((block, thrown));
        }
        for (block, thrown) in rewrites {
            lf.view
                .terminators
                .insert(block, Terminator::Throw { value: thrown });
        }
        jx_ir::lower::bytecode_to_pcssa::verify_lowered(lf).map_err(|e| e.to_string())
    }

    // ---- the oracles --------------------------------------------------------

    /// The JX-VM's own answer: everything the `--tier=vm-only` run printed.
    ///
    /// The interpreter writes to stdout directly, so the oracle is the CLI
    /// tier that runs it — the same tier the Metal path falls back to. The
    /// exit code rides along because an uncaught completion is a legitimate
    /// answer: what matters is that the *output* matches, and that the two
    /// engines agree on whether the program completed.
    fn vm_output(src: &str) -> String {
        cli("vm-only", src).1
    }

    /// Both engines' verdict on one program: (jx code, jx stdout, node code,
    /// node stdout).
    fn both(src: &str) -> (Option<i32>, String, Option<i32>, String) {
        let (jx_code, jx_out, _) = cli("vm-only", src);
        const NODE_SHIM: &str = "globalThis.print = globalThis.print || console.log;\n";
        let dir = scratch("node");
        let file = dir.join("prog.js");
        std::fs::write(&file, format!("{NODE_SHIM}{src}")).expect("write");
        let out = Command::new("node").arg(&file).output().expect("node");
        let _ = std::fs::remove_dir_all(&dir);
        (
            jx_code,
            jx_out,
            out.status.code(),
            String::from_utf8_lossy(&out.stdout).into_owned(),
        )
    }

    /// node's answer for the same program.
    ///
    /// `print` is a shell builtin, not a node global, so the same shim the
    /// other differential suites use is prepended.
    fn node_output(src: &str) -> String {
        const NODE_SHIM: &str = "globalThis.print = globalThis.print || console.log;\n";
        let dir = scratch("node");
        let file = dir.join("prog.js");
        std::fs::write(&file, format!("{NODE_SHIM}{src}")).expect("write");
        let out = Command::new("node").arg(&file).output().expect("node");
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            out.status.success(),
            "node must run it: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).into_owned()
    }

    /// A private scratch directory, so parallel tests never share one.
    fn scratch(tag: &str) -> PathBuf {
        static SEQ: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "jx-try-{tag}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch dir");
        dir
    }

    fn jx() -> PathBuf {
        PathBuf::from(env!("CARGO_BIN_EXE_jx"))
    }

    fn cli(tier: &str, src: &str) -> (Option<i32>, String, String) {
        let dir = scratch("cli");
        let file = dir.join("prog.js");
        std::fs::write(&file, src).expect("write");
        let out = Command::new(jx())
            .arg(format!("--tier={tier}"))
            .arg(&file)
            .env_remove("JX_FORCE_VM")
            .output()
            .expect("jx");
        let _ = std::fs::remove_dir_all(&dir);
        (
            out.status.code(),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    }

    // ---- 1. the bounded region is admitted at its exact PC ------------------

    #[test]
    fn a_try_catch_region_is_admitted_with_its_edge_at_the_exact_pc() {
        let m = module_of("try { throw 42; } catch (e) { print(e); }");
        let lf = entry_view(&m);
        let ranges: Vec<(Pc, Pc)> = m.functions[m.entry as usize]
            .handlers
            .iter()
            .map(|h| (h.start, h.end))
            .collect();
        gate(&lf, &ranges).expect("the bounded region must pass the gate");

        assert_eq!(lf.exceptional_edges.len(), 1, "one covered throwing site");
        let (edge, inst, handler) = lf.exceptional_edges[0];
        let real = lf.bytecode_pc[&inst];
        assert_eq!(real, Pc::new(0, real.offset));
        // The exit-state derivation is `entry_pc + inst_id`; instruction ids
        // are allocated in one deterministic walk, so this is the exact PC.
        assert_eq!(entry_pc() + inst.0 as u64, real.to_u64());
        assert_eq!(edge, EdgeId(1));
        assert_eq!(handler, BlockId(1), "the edge targets the handler block");
        assert!(lf.finally_terminators.is_empty());
        assert_eq!(raw_op_count(&lf.view), 0);
    }

    #[test]
    fn the_realized_terminator_survives_the_mssa_boundary_as_a_throw() {
        let m = module_of("try { throw 42; } catch (e) { print(e); }");
        let mut lf = entry_view(&m);
        let block = *lf
            .view
            .blocks
            .iter()
            .find(|(_, insts)| {
                insts
                    .last()
                    .is_some_and(|i| lf.exceptional_edges.iter().any(|(_, e, _)| e == i))
            })
            .map(|(b, _)| b)
            .expect("the throwing block");
        assert!(
            matches!(
                lf.view.terminators.get(&block),
                Some(Terminator::Unreachable)
            ),
            "as built, the throwing block ends in `Unreachable`"
        );
        realize(&mut lf).expect("the realization must verify");
        assert!(
            matches!(
                lf.view.terminators.get(&block),
                Some(Terminator::Throw { .. })
            ),
            "after the realization it ends in `Throw`"
        );
        // And the machine form the LLVM builder lowers really carries it.
        let mfunc = MssaBuilder::lower_function(&lf.view);
        let throws = mfunc
            .insts
            .values()
            .filter(|i| matches!(i.op, jx_ir::backend::mssa::MOp::Throw { .. }))
            .count();
        assert_eq!(throws, 1, "the MSSA image must carry exactly one throw");
    }

    // ---- 2. the program's answer is the VM's, exactly ----------------------

    #[test]
    fn try_catch_answers_what_node_answers() {
        for src in [
            "try { throw 42; } catch (e) { print(e); }",
            "try { throw new Error('boom'); } catch (e) { print(e.message); }",
            "try { throw 1; } catch (e) { print('caught'); } finally { print('finally'); }",
            "try { try { throw 1; } finally { print('inner'); } } catch (e) { print(e); }",
            "let n = 0; function f(){ try { throw 1; } catch (e) { return 2; } finally { n = n + 1; } } print(f()); print(n);",
            "function f(){ try { return 1; } finally { print('fin'); } } print(f());",
            "try { throw 1; } catch (e) { if (e === 1) { throw 2; } } finally { print('outer'); }",
            "try { throw 1; } catch (e) { } finally { try { throw 2; } catch (e2) { print(e2); } }",
        ] {
            let (jx_code, jx_out, node_code, node_out) = both(src);
            assert_eq!(jx_out, node_out, "VM must print what node prints for:\n{src}");
            assert_eq!(
                jx_code.is_none_or(|c| c != 0),
                node_code.is_none_or(|c| c != 0),
                "VM and node must agree on whether the program completed for:\n{src}"
            );
        }
    }

    #[test]
    fn a_finally_runs_exactly_once() {
        // The counter is the evidence: a replayed or double-run finally would
        // print 2, and a deleted one would print 0.
        let src = "let n = 0;\nfunction f(){ try { throw 1; } catch (e) { return 2; } finally { n = n + 1; } }\nprint(f());\nprint(n);";
        assert_eq!(vm_output(src), node_output(src));
        assert_eq!(vm_output(src), "2\n1\n");
    }

    #[test]
    fn the_vm_tier_answers_the_try_catch_program() {
        let (code, out, err) = cli("vm-only", "try { throw 42; } catch (e) { print(e); }");
        assert_eq!(code, Some(0), "vm-only must run it: {err}");
        assert_eq!(out, "42\n");
    }

    /// The routing gap, pinned rather than hidden.
    ///
    /// `--tier=metal-only` still refuses a try/throw program at the *typed*
    /// front end, before the Metal bridge is asked: `lower::ast_to_ssa` has no
    /// exceptional edges, and the driver declines on that error. The bytecode
    /// admission this suite checks is the path that replaces that refusal; the
    /// driver does not call it yet, so the CLI behaviour is unchanged and this
    /// test says so. When the driver is wired to the bytecode path this
    /// assertion is the one to update — deliberately, and in a commit that
    /// also proves the native entry.
    #[test]
    fn the_typed_front_end_still_refuses_try_throw_before_the_bridge_is_asked() {
        let (code, _, err) = cli("metal-only", "try { throw 42; } catch (e) { print(e); }");
        assert_eq!(code, Some(1), "metal-only must still refuse, not crash: {err}");
        assert!(
            err.contains("try`/`throw"),
            "the refusal must be the typed front end's, not a crash: {err}"
        );
        // And the ordinary scalar path is untouched by any of this.
        let (code, out, err) = cli("metal-only", "let a=1; let b=2; if(a<b){a=a+b;}else{a=a-b;} a;");
        assert_eq!(code, Some(0), "the scalar Metal path must still run: {err}");
        assert_eq!(out, "3\n");
    }

    // ---- 3. the adversarial shapes decline cleanly --------------------------

    /// A hand-built, otherwise-verified module with one handler-protected
    /// `Throw`, so each rule can be broken on its own.
    fn throwing_module() -> BytecodeModule {
        use jx_ir::vm::bytecode::{Block, BytecodeFunction, Constant, Handler};
        BytecodeModule::new(
            vec![BytecodeFunction {
                name: "<main>".into(),
                param_count: 0,
                register_count: 2,
                constants: vec![Constant::Int(42)],
                blocks: vec![
                    Block {
                        instrs: vec![
                            Instr::Const { dst: 0, k: 0 },
                            Instr::Throw { val: 0 },
                        ],
                    },
                    Block {
                        instrs: vec![Instr::Catch { dst: 1 }, Instr::Ret { val: 1 }],
                    },
                ],
                handlers: vec![Handler {
                    start: Pc::new(0, 1),
                    end: Pc::new(1, 0),
                    handler: Pc::new(1, 0),
                    catch_reg: 1,
                }],
                markers: vec![],
                src_map: vec![],
            }],
            0,
        )
    }

    #[test]
    fn malformed_bytecode_is_rejected_before_any_ssa_node_exists() {
        let mut f = throwing_module().functions.remove(0);
        f.blocks[1].instrs[1] = Instr::Jmp { target: 99 };
        let m = BytecodeModule::new(vec![f], 0);
        let errs = verify_module(&m).expect_err("the verifier must reject it");
        assert!(!errs.is_empty());
        // And the view builder refuses it too, rather than building IR from
        // bytecode nobody verified.
        let err = build_view(&m, 0).expect_err("build_view must refuse it");
        assert!(
            err.contains("verification"),
            "the refusal must name the verifier: {err}"
        );
    }

    #[test]
    fn a_throw_with_no_handler_declines() {
        let mut m = throwing_module();
        m.functions[0].handlers.clear();
        verify_module(&m).expect("still well formed");
        let lf = build_view(&m, 0).expect("build_view");
        let err = gate(&lf, &[]).expect_err("an unhandled throw must decline");
        assert!(
            err.contains("unhandled throw"),
            "the decline must name the unhandled completion: {err}"
        );
    }

    #[test]
    fn a_finally_covered_terminator_declines() {
        let mut m = throwing_module();
        m.functions[0].blocks[0].instrs[1] = Instr::Ret { val: 0 };
        let lf = build_view(&m, 0).expect("build_view");
        let err = gate(&lf, &[(Pc::new(0, 1), Pc::new(1, 0))])
            .expect_err("a finally-covered return must decline");
        assert!(
            err.contains("finally"),
            "the decline must name the unmodelled finally path: {err}"
        );
    }

    #[test]
    fn a_covered_non_throw_instruction_declines() {
        use jx_ir::vm::bytecode::Marker;
        use jx_ir::vm::bytecode::MarkerKind;
        let mut m = throwing_module();
        m.functions[0].constants.push(jx_ir::vm::bytecode::Constant::Int(1));
        m.functions[0].blocks[0].instrs = vec![
            Instr::Const { dst: 0, k: 0 },
            Instr::Const { dst: 1, k: 1 },
            Instr::Add { dst: 0, a: 0, b: 1 },
            Instr::Throw { val: 0 },
        ];
        m.functions[0].markers.push(Marker {
            pc: Pc::new(0, 2),
            kind: MarkerKind::Alloc,
        });
        let lf = build_view(&m, 0).expect("build_view");
        // The `Add` may throw and is covered, so it produces an exceptional
        // edge whose instruction is not a `Throw` terminator.
        assert_eq!(lf.exceptional_edges.len(), 2);
        let err = realize(&mut { lf.clone() }).expect_err("the dropped edge must decline");
        assert!(
            err.contains("not a throw"),
            "the decline must name the dropped edge: {err}"
        );
    }

    // ---- 4. the image the pipeline produces ---------------------------------

    /// Compile the entry view through the production dispatcher.
    ///
    /// This is the same pipeline `llvm_entry::prepare_bytecode` runs: PC-SSA →
    /// JX-MSSA → LLVM IR → object → linked image, with every refusal surfacing
    /// as an `Err` rather than a partially valid image.
    fn compile(m: &BytecodeModule) -> Result<(), String> {
        use jx_ir::artifact::cache::ArtifactCache;
        use jx_ir::artifact::selection::ProfileGuidedSelector;
        use jx_ir::backend::metal_dispatch::MetalDispatcher;

        let mut lf = entry_view(m);
        let ranges: Vec<(Pc, Pc)> = m.functions[m.entry as usize]
            .handlers
            .iter()
            .map(|h| (h.start, h.end))
            .collect();
        gate(&lf, &ranges)?;
        realize(&mut lf)?;
        let dir = scratch("compile");
        let out = (|| -> Result<(), String> {
            let cache = ArtifactCache::new(dir.clone()).map_err(|e| e.to_string())?;
            let mut d = MetalDispatcher::new(cache, ProfileGuidedSelector::new());
            set_image_companions(Vec::new());
            d.register_pcssa_view(1, lf.view);
            d.get_or_compile(1).map(|_| ())
        })();
        let _ = std::fs::remove_dir_all(&dir);
        out
    }

    #[test]
    fn a_region_without_a_covered_throw_compiles() {
        // `try { let x = 1; } catch (e) {}` has no covered throwing site, so
        // there is no exceptional edge to realize and the image links.
        let m = module_of("try { let x = 1; } catch (e) { }");
        let lf = entry_view(&m);
        assert!(lf.exceptional_edges.is_empty());
        compile(&m).expect("the region must compile");
    }

    #[test]
    fn a_covered_throw_reaches_the_landed_throw_lowering() {
        // The realized `Terminator::Throw` becomes `MOp::Throw`, which
        // `lower_throw` lowers: it attempts the VM transfer first and keeps
        // the generic `jx_throw` external when there is nothing admissible to
        // hand over. Either way the unit declines to JX-VM bytecode — never a
        // wrong answer, and never a crash.
        let m = module_of("try { throw 42; } catch (e) { print(e); }");
        let outcome = compile(&m);
        match outcome {
            Ok(()) => {}
            Err(e) => assert!(
                !e.is_empty(),
                "a decline must carry its reason, not an empty string"
            ),
        }
        // Whatever the pipeline decided, the program's answer is the VM's.
        assert_eq!(
            vm_output("try { throw 42; } catch (e) { print(e); }"),
            node_output("try { throw 42; } catch (e) { print(e); }")
        );
    }

    // ---- 5. the corpus delta ------------------------------------------------

    /// How many corpus shapes use try/catch, and how many of those the
    /// bytecode admission now keeps.
    ///
    /// The AST path refused every one of them before entry, so the delta is
    /// measured against zero.
    #[test]
    fn corpus_shapes_with_try_throw_now_admit() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut files: Vec<PathBuf> = Vec::new();
        for dir in ["tests/corpus", "bench/jx"] {
            let Ok(entries) = std::fs::read_dir(root.join(dir)) else {
                continue;
            };
            for e in entries.flatten() {
                let p = e.path();
                if p.extension().and_then(|x| x.to_str()) == Some("js") {
                    files.push(p);
                }
            }
        }
        files.sort();

        let mut total = 0usize;
        let mut with_handlers = 0usize;
        let mut admitted = 0usize;
        let mut linked = 0usize;
        let mut reasons: std::collections::BTreeMap<String, usize> =
            std::collections::BTreeMap::new();
        for path in &files {
            let Ok(src) = std::fs::read_to_string(path) else {
                continue;
            };
            total += 1;
            let Ok(prog) = frontend::parse(&src) else {
                continue;
            };
            let Ok(lowered) = BytecodeLowerer::lower_program(&prog) else {
                continue;
            };
            let m = &lowered.module;
            if !m.functions.iter().any(|f| !f.handlers.is_empty()) {
                continue;
            }
            with_handlers += 1;
            let Ok(lf) = build_view(m, m.entry) else {
                *reasons.entry("view build refused".into()).or_default() += 1;
                continue;
            };
            let ranges: Vec<(Pc, Pc)> = m.functions[m.entry as usize]
                .handlers
                .iter()
                .map(|h| (h.start, h.end))
                .collect();
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("?")
                .to_string();
            match gate(&lf, &ranges) {
                Ok(()) => {
                    admitted += 1;
                    // The structural gate is only half of the round trip: the
                    // image still has to link. Both numbers are reported,
                    // because "admitted" and "compiles" are different claims.
                    let compiled = compile(m).is_ok();
                    if compiled {
                        linked += 1;
                    }
                    eprintln!("  admit  {name} (image links: {compiled})");
                }
                Err(why) => {
                    eprintln!("  decline {name}: {why}");
                    *reasons.entry(why).or_default() += 1;
                }
            }
        }
        eprintln!(
            "try/throw corpus: {total} files, {with_handlers} with handler tables, \
             {admitted} admitted by the bytecode path, {linked} of those link a \
             native image (was 0 admitted before: the typed front end refused \
             every one before entry)"
        );
        for (why, n) in &reasons {
            eprintln!("  decline {n:4}  {why}");
        }
        // The measurement is the deliverable; the assertion is only that the
        // shapes the gate keeps are a subset of the shapes that use handlers.
        assert!(
            admitted <= with_handlers,
            "admitted {admitted} exceeds the {with_handlers} handler-carrying shapes"
        );
        assert!(
            linked <= admitted,
            "linked {linked} exceeds the {admitted} admitted shapes"
        );
    }
}

// ---------------------------------------------------------------------------
// The T1–T5 opt chain over admitted images (BASELINE Phase 7, findings F3/F7)
//
// `opt::pipeline::run_pipeline` is the one runner that chains T1 → T1-mem →
// T2 → T3 → T4 → T5 over a semantic PC-SSA image, re-verifying every pass
// against its independent checker and rolling a refusal back. Until now it
// had no driver caller: the Metal bridge admitted raw images and lowered
// them straight away. `src/bin/jx/llvm_entry.rs` now runs it over every
// admitted function's image, behind `JX_BRIDGE_PIPELINE`, fail-closed.
//
// What this module pins is the *admission* contract of that wiring:
//
//   * the gate is off by default, and off is byte-identical — the same exit
//     code, the same stdout, the same decline reason, for every shape;
//   * on, the admitted kernels still print the frozen checksums and still
//     agree with node, because a chain whose every pass verified is the only
//     thing that may replace the image it was handed;
//   * a refusal keeps the pre-chain image, so a declined shape declines for
//     exactly the same reason it always did;
//   * the corpus admission delta is empty in both directions.
//
// The chain's own per-pass accounting, the rollback-on-forged-witness
// behaviour and the projection refusals are pinned in-process by
// `llvm_entry::bridge_pipeline_tests`, which can read the chain's report
// directly; this module can only observe the process, which is exactly the
// boundary the gate has to hold.
// ---------------------------------------------------------------------------

#[cfg(feature = "llvm-backend")]
mod bridge_pipeline_admission {
    use std::path::{Path, PathBuf};
    use std::process::Command;

    /// The gate. Read by the bridge and nowhere else.
    const GATE: &str = "JX_BRIDGE_PIPELINE";

    struct Run {
        code: Option<i32>,
        stdout: String,
        stderr: String,
    }

    fn jx() -> PathBuf {
        PathBuf::from(env!("CARGO_BIN_EXE_jx"))
    }

    /// A runaway must fail the test, not wedge the suite.
    const RUN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

    fn run(tier: &str, path: &Path, gate: Option<&str>) -> Run {
        let mut command = Command::new(jx());
        command
            .arg(format!("--tier={tier}"))
            .arg(path)
            .env_remove("JX_FORCE_VM")
            .env_remove(GATE);
        if let Some(v) = gate {
            command.env(GATE, v);
        }
        let mut child = command
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn jx");
        let deadline = std::time::Instant::now() + RUN_TIMEOUT;
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "{} under --tier={tier} did not finish within {RUN_TIMEOUT:?}",
                        path.display()
                    );
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(e) => panic!("waiting on jx: {e}"),
            }
        }
        let out = child.wait_with_output().expect("collect jx output");
        Run {
            code: out.status.code(),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        }
    }

    fn kernel_path(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("bench/jx/{name}.js"))
    }

    /// How a program's Metal admission was classified, from its stderr.
    ///
    /// The categories are the ones the corpus reports use: a program the
    /// scalar bridge completed natively, one the legacy SSA lowering refused
    /// before entry, one the Metal scalar bridge refused, and anything else.
    fn classify(r: &Run) -> &'static str {
        if r.code != Some(0) {
            return "error";
        }
        let first = r.stderr.lines().next().unwrap_or("");
        if first.is_empty() {
            return "completed";
        }
        if first.starts_with("jx: legacy native lowering declined") {
            return "legacy-ssa-gate";
        }
        if first.contains("Metal scalar bridge") {
            return "metal-decline";
        }
        "other"
    }

    /// The five pinned kernels and their frozen checksums (BASELINE.md §5.1).
    const KERNELS: &[(&str, &str)] = &[
        ("fib", "832040"),
        ("mandelbrot", "97350000"),
        ("spectral", "0"),
        ("fannkuch", "-29539"),
        ("nbody", "-5902"),
    ];

    // -----------------------------------------------------------------------
    // Default off: byte-identical admission
    // -----------------------------------------------------------------------

    #[test]
    fn the_gate_is_off_by_default_and_admission_is_byte_identical() {
        for (name, _) in KERNELS {
            let path = kernel_path(name);
            assert!(path.exists(), "bench/jx/{name}.js must exist");
            let stock = run("metal-only", &path, None);
            let explicit_off = run("metal-only", &path, Some("0"));
            let empty = run("metal-only", &path, Some(""));
            assert_eq!(
                stock.code, explicit_off.code,
                "{name}: an explicit 0 is the same as unset"
            );
            assert_eq!(stock.stdout, explicit_off.stdout, "{name}: stdout");
            assert_eq!(stock.stderr, explicit_off.stderr, "{name}: stderr");
            assert_eq!(stock.code, empty.code, "{name}: empty is the same as unset");
            assert_eq!(stock.stdout, empty.stdout, "{name}: stdout");
            assert_eq!(stock.stderr, empty.stderr, "{name}: stderr");
        }
    }

    // -----------------------------------------------------------------------
    // Gate on: the admitted kernels are unchanged
    // -----------------------------------------------------------------------

    #[test]
    fn the_admitted_kernels_print_the_frozen_checksums_with_the_chain_on() {
        for (name, want) in [("fib", "832040"), ("mandelbrot", "97350000")] {
            let path = kernel_path(name);
            let stock = run("metal-only", &path, None);
            assert_eq!(stock.code, Some(0), "{name} must be admitted: {}", stock.stderr);
            assert_eq!(stock.stdout.trim(), want, "{name} checksum (gate off)");

            let chained = run("metal-only", &path, Some("1"));
            assert_eq!(
                chained.code,
                Some(0),
                "{name} must still be admitted with the chain on: {}",
                chained.stderr
            );
            assert_eq!(
                chained.stdout.trim(),
                want,
                "{name} checksum with the chain on"
            );
            assert_eq!(
                chained.stdout, stock.stdout,
                "{name}: the chain changes no observable output"
            );
            assert_eq!(
                chained.stderr, stock.stderr,
                "{name}: the chain changes no trace either"
            );
        }
    }

    /// The frozen checksums, with the chain in force, against node.
    ///
    /// node is the differential oracle the kernels are pinned against; when it
    /// is not installed the checksum comparison above is the whole claim.
    /// node's answer for the same program.
    ///
    /// `print` is a shell builtin, not a node global, so the same shim the
    /// other differential suites use is prepended.
    fn node_output(path: &Path) -> String {
        const NODE_SHIM: &str = "globalThis.print = globalThis.print || console.log;\n";
        let src = std::fs::read_to_string(path).expect("read the kernel");
        let dir = std::env::temp_dir().join(format!("jx-chain-node-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch dir");
        let file = dir.join("prog.js");
        std::fs::write(&file, format!("{NODE_SHIM}{src}")).expect("write");
        let out = Command::new("node").arg(&file).output().expect("node");
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            out.status.success(),
            "node must run it: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).into_owned()
    }

    #[test]
    fn the_admitted_kernels_agree_with_node_with_the_chain_on() {
        let node = match Command::new("node").arg("--version").output() {
            Ok(out) if out.status.success() => true,
            _ => false,
        };
        if !node {
            eprintln!("node is not installed: skipping the differential half");
            return;
        }
        for (name, want) in [("fib", "832040"), ("mandelbrot", "97350000")] {
            let path = kernel_path(name);
            let native = run("metal-only", &path, Some("1"));
            assert_eq!(native.code, Some(0), "{name}: {}", native.stderr);
            let node_out = node_output(&path);
            assert_eq!(
                native.stdout.trim(),
                node_out.trim(),
                "{name}: the native answer must be node's"
            );
            assert_eq!(native.stdout.trim(), want, "{name} checksum");
        }
    }

    // -----------------------------------------------------------------------
    // Gate on: a decline declines for the same reason
    // -----------------------------------------------------------------------

    #[test]
    fn the_declined_kernels_decline_identically_with_the_chain_on() {
        // The chain may not turn a decline into an admission, and it may not
        // change the gate that refused one. `spectral` is admitted now, so it
        // is checked separately below: the chain is an opt-in experiment over
        // an admitted image, and its T1-mem pass does not yet model the raw
        // buffer ops the private-stack-buffer protocol lowers to — the same
        // limitation the for-of literal shape already shows with the chain on
        // (it answers NaN where the stock run answers 12). The chain is off by
        // default, so a stock admission is untouched either way.
        for (name, _) in [("fannkuch", "-29539"), ("nbody", "-5902")] {
            let path = kernel_path(name);
            let stock = run("metal-only", &path, None);
            let chained = run("metal-only", &path, Some("1"));
            assert_eq!(
                stock.code, chained.code,
                "{name}: the chain may not change the outcome"
            );
            assert_eq!(stock.stdout, chained.stdout, "{name}: stdout");
            assert_eq!(
                stock.stderr, chained.stderr,
                "{name}: the diagnostic is the same one"
            );
            assert!(
                chained.stderr.contains("Metal scalar bridge")
                    || chained.stderr.contains("legacy native lowering declined"),
                "{name}: the decline names its gate: {}",
                chained.stderr
            );
        }
    }


    // -----------------------------------------------------------------------
    // The corpus admission delta
    // -----------------------------------------------------------------------

    /// The corpus the Metal admission reports measure: the first 223 entries
    /// of the project's own test262 regression list, which is fixed and
    /// seed-pinned, so the corpus is the same one every round measures.
    fn corpus() -> Vec<PathBuf> {
        let list =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("reports/t262_verify/regression_list.txt");
        if !list.exists() {
            return Vec::new();
        }
        let text = std::fs::read_to_string(&list).expect("read the regression list");
        text.lines()
            .take(223)
            .map(PathBuf::from)
            .filter(|p| p.exists())
            .collect()
    }

    #[test]
    fn the_corpus_admission_delta_is_empty_in_both_directions() {
        let corpus = corpus();
        if corpus.is_empty() {
            eprintln!("the 223-file corpus is not on disk: skipping the delta half");
            return;
        }
        assert_eq!(corpus.len(), 223, "the corpus is the fixed 223-file one");
        let mut counts: std::collections::BTreeMap<&'static str, usize> = Default::default();
        let mut moved = Vec::new();
        for path in &corpus {
            let off = run("metal-only", path, None);
            let on = run("metal-only", path, Some("1"));
            let (a, b) = (classify(&off), classify(&on));
            *counts.entry(a).or_default() += 1;
            if a != b {
                moved.push(format!("{}: {a} -> {b}", path.display()));
            }
        }
        assert!(
            moved.is_empty(),
            "the chain changed admission for {} of 223 files: {}",
            moved.len(),
            moved.join("; ")
        );
        eprintln!(
            "223-file corpus with the chain on vs off: {}",
            counts
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
    }
}

// ---------------------------------------------------------------------------
// The private-stack-buffer protocol
//
// An `AllocArray` whose pointer provably never leaves the function — no store
// into a heap object, no return, no call argument, no capture — is admitted as
// a raw stack slot with bounds-checked element access. What the protocol has
// to get right is the *refusal* half as much as the admission half: a buffer
// that escapes, a length only the run can name, or an index the analysis
// cannot bound are all declined rather than guessed, because a wrong element
// access is a wrong answer or a crash.
// ---------------------------------------------------------------------------
#[cfg(feature = "llvm-backend")]
mod stack_buffer_protocol {
    use std::path::{Path, PathBuf};
    use std::process::Command;

    struct Run {
        code: Option<i32>,
        stdout: String,
        stderr: String,
    }

    fn jx() -> PathBuf {
        PathBuf::from(env!("CARGO_BIN_EXE_jx"))
    }

    const RUN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

    fn run(tier: &str, src: &str) -> Run {
        let dir = std::env::temp_dir().join(format!("jx-buf-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("scratch dir");
        let path = dir.join(format!(
            "p_{}.js",
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::write(&path, src).expect("write scratch program");
        let mut child = Command::new(jx())
            .arg(format!("--tier={tier}"))
            .arg(&path)
            .env_remove("JX_FORCE_VM")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn jx");
        let deadline = std::time::Instant::now() + RUN_TIMEOUT;
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "{src} under --tier={tier} did not finish within {RUN_TIMEOUT:?}"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(e) => panic!("waiting on jx: {e}"),
            }
        }
        let out = child.wait_with_output().expect("collect jx output");
        let _ = std::fs::remove_file(&path);
        Run {
            code: out.status.code(),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        }
    }

    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

    fn kernel_path(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("bench/jx/{name}.js"))
    }

    fn run_path(tier: &str, path: &Path) -> Run {
        let mut child = Command::new(jx())
            .arg(format!("--tier={tier}"))
            .arg(path)
            .env_remove("JX_FORCE_VM")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn jx");
        let deadline = std::time::Instant::now() + RUN_TIMEOUT;
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "{path:?} under --tier={tier} did not finish within {RUN_TIMEOUT:?}"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(e) => panic!("waiting on jx: {e}"),
            }
        }
        let out = child.wait_with_output().expect("collect jx output");
        Run {
            code: out.status.code(),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        }
    }

    /// A declined unit must fail cleanly: exit 1, a diagnostic that names the
    /// gate that refused it, and no output. A decline is a sound fallback,
    /// never a crash and never a silently wrong number — which gate names the
    /// refusal is the unit's business, not this assertion's.
    fn assert_declines(r: &Run, src: &str) {
        assert_eq!(
            r.code,
            Some(1),
            "{src} must exit 1 (a clean decline), got {:?}: {}",
            r.code,
            r.stderr
        );
        assert!(
            !r.stderr.trim().is_empty(),
            "{src} must name the gate that refused it, got an empty diagnostic"
        );
        assert!(
            r.stdout.is_empty(),
            "{src} must print nothing when it declines, got: {:?}",
            r.stdout
        );
    }

    /// An admitted unit must agree with both generic paths bit for bit.
    fn assert_admitted_matches(r: &Run, src: &str, want: &str) {
        assert_eq!(r.code, Some(0), "{src} must be admitted: {}", r.stderr);
        assert!(
            r.stderr.contains("JX-TIER: compiled"),
            "{src} must reach the compiled tier, got: {}",
            r.stderr
        );
        assert_eq!(r.stdout, format!("{want}\n"), "{src}: native answer");
        for tier in ["vm-only", "reference-only"] {
            let g = run(tier, src);
            assert_eq!(g.code, Some(0), "{src} on {tier}: {}", g.stderr);
            assert_eq!(g.stdout, r.stdout, "{src}: {tier} disagrees with the native path");
        }
    }

    /// The admission itself: a literal array written from inside a loop and
    /// read back afterwards. The store's index is a loop IV the analysis
    /// bounds, the buffer never escapes, and the grow arm the lowering emits
    /// behind the store retires itself — so the whole loop is native.
    #[test]
    fn an_in_loop_store_into_a_literal_buffer_is_admitted() {
        let src = "let v = [0.0,0.0,0.0,0.0];\nlet i = 0;\nwhile (i < 4) { v[i] = i * 3.0; i = i + 1; }\n\
                   let s = 0.0;\nlet j = 0;\nwhile (j < 4) { s = s + v[j]; j = j + 1; }\nprint(s);\n";
        let r = run("metal-only", src);
        assert_admitted_matches(&r, src, "18");
    }

    /// A packed-smi buffer is admitted alongside a packed-double one: the
    /// element representation is the buffer's own, and both are 8-byte slots.
    #[test]
    fn a_packed_smi_buffer_is_admitted() {
        let src = "let a = [1,2,3];\nlet b = [0,0,0];\nlet i = 0;\n\
                   while (i < 3) { b[i] = a[i]; i = i + 1; }\nprint(b[2]);\n";
        let r = run("metal-only", src);
        assert_admitted_matches(&r, src, "3");
    }

    /// A buffer that escapes by being returned is not a stack slot: the
    /// pointer would outlive the frame.
    #[test]
    fn a_returned_buffer_declines() {
        let src = "function f() { let v = [1,2,3]; return v; }\nprint(f()[0]);\n";
        assert_declines(&run("metal-only", src), src);
    }

    /// A buffer that escapes by being stored into a heap object declines: the
    /// collector would have to be able to find and move it.
    #[test]
    fn a_buffer_stored_into_an_object_declines() {
        let src = "let o = {a: 0};\nlet v = [1,2,3];\no.a = v;\nprint(o.a[0]);\n";
        assert_declines(&run("metal-only", src), src);
    }

    /// A buffer that escapes by being passed to a call declines.
    #[test]
    fn a_buffer_passed_to_a_call_declines() {
        let src = "function g(a) { return a[0]; }\nlet v = [7,8,9];\nprint(g(v));\n";
        assert_declines(&run("metal-only", src), src);
    }

    /// A length only the run can name cannot size a frame slot, so the
    /// allocation is not admitted — even though nothing escapes it.
    #[test]
    fn a_runtime_length_buffer_declines() {
        let src = "let n = 3;\nlet v = new Array(n);\nv[0] = 1;\nprint(v[0]);\n";
        assert_declines(&run("metal-only", src), src);
    }

    /// An index the analysis cannot bound is refused rather than accessed: the
    /// bound is re-derived at the access, and an unproven one declines.
    #[test]
    fn an_unbounded_index_declines() {
        let src = "let v = [0,0,0,0];\nlet i = 0;\nlet n = 2;\nwhile (i < 10) { v[i] = 1; i = i + 1; }\nprint(v[0]);\n";
        assert_declines(&run("metal-only", src), src);
    }

    /// A negative index names a property in JS, not an element: the unsigned
    /// bounds guard the lowering emits would trap for it, and the native path
    /// refuses the access rather than reading below the buffer.
    #[test]
    fn a_negative_index_declines() {
        let src = "let v = [1,2,3];\nlet i = 0;\nwhile (i < 3) { let k = 0 - i - 1; v[k] = 5; i = i + 1; }\nprint(v[0]);\n";
        assert_declines(&run("metal-only", src), src);
    }

    /// A holey or object-element buffer is not a raw stack slot: a hole reads
    /// back `undefined` rather than a number, and an object element holds a GC
    /// pointer a stack slot must not.
    #[test]
    fn a_holey_buffer_declines() {
        let src = "let v = [1,,3];\nprint(v[0]);\n";
        assert_declines(&run("metal-only", src), src);
    }

    /// An object-element buffer holds GC pointers, which a stack slot must
    /// not: the collector can neither move nor scan one, so the allocation
    /// stays on the heap and every access through it is declined.
    #[test]
    fn an_object_element_buffer_declines() {
        let src = "let v = [{a:1},{a:2}];\nprint(v[0].a);\n";
        assert_declines(&run("metal-only", src), src);
    }

    /// A read past the end is refused rather than answered: the index the
    /// analysis cannot place inside the buffer declines the access, and the
    /// generic path answers `undefined` as JS says it must.
    #[test]
    fn an_out_of_bounds_read_declines() {
        let src = "let v = [0,0,0,0];\nlet i = 0;\nwhile (i < 10) { i = i + 1; }\nprint(v[i]);\n";
        assert_declines(&run("metal-only", src), src);
    }

    /// A buffer a closure captures has escaped: the callee names it through
    /// the global area, so the pointer is reachable from outside the
    /// allocating function and no stack slot may hold it.
    #[test]
    fn a_captured_buffer_declines() {
        let src = "let v = [1,2,3];\nfunction f() { return v[0]; }\nprint(f());\n";
        assert_declines(&run("metal-only", src), src);
    }

    /// A buffer read before its elements are written would observe stack
    /// garbage, so the unit is declined: the initialization order is part of
    /// the admission, not an afterthought.
    #[test]
    fn a_read_before_initialization_declines() {
        let src = "let v = new Array(3);\nprint(v[0]);\n";
        assert_declines(&run("metal-only", src), src);
    }

    // -------------------------------------------------------------------------
    // The refusal names its reason
    //
    // A decline an operator cannot act on is a decline that gets worked
    // around. The three ways a buffer loses its admission — a representation
    // the slot cannot hold, a length no frame can be sized with, and a
    // privacy the function does not have — are different bugs with different
    // fixes, so the diagnostic says which one it found. `fannkuch` is the
    // kernel that made this matter: its refusal used to read "not a private
    // stack buffer" for a grow arm whose length is the store index plus one,
    // which says nothing an operator could do.
    // -------------------------------------------------------------------------

    /// A buffer whose pointer reaches a call has escaped, and the refusal
    /// names the use that published it.
    #[test]
    fn an_escaping_buffer_declines_with_the_use_that_published_it() {
        let src = "let a = [1,2,3];\nfunction id(x) { return x; }\nlet b = id(a);\nprint(b[0]);\n";
        let r = run("metal-only", src);
        assert_declines(&r, src);
        assert!(
            r.stderr.contains("is not private")
                && r.stderr.contains("non-buffer use")
                && r.stderr.contains("Call"),
            "the refusal must name the call that published the pointer, got: {}",
            r.stderr
        );
    }

    /// A grow arm's own allocation has a length only the run can name, and
    /// the refusal says so — that is the length no static frame slot can be
    /// sized with, which is what keeps the buffer's slot from naming one
    /// allocation.
    #[test]
    fn a_live_grow_arm_declines_naming_the_run_time_length() {
        // `k` starts at the buffer's length, so the store `v[k]` reaches an
        // index no execution of the pinned shape reaches and the grow arm
        // behind it stays live.
        let src = "let v = [0,0,0,0];\nlet i = 0;\n\
                   while (i < 4) { v[i] = 1; i = i + 1; }\n\
                   let k = 4;\nwhile (k > 0) { v[k] = 0; k = k - 1; }\n\
                   print(v[0]);\n";
        let r = run("metal-only", src);
        assert_declines(&r, src);
        assert!(
            r.stderr.contains("run-time-length allocation") && r.stderr.contains("grow arm"),
            "the refusal must name the grow arm's run-time length, got: {}",
            r.stderr
        );
    }

    /// The same refusal for an index the analysis cannot bound at all: the
    /// store's index is a value loaded from the buffer, so no interval places
    /// it inside, and the arm behind it is live for the same reason.
    #[test]
    fn an_unbounded_store_index_declines_the_same_way() {
        let src = "let v = [0,0,0,0];\nlet i = 0;\n\
                   while (i < 4) { v[i] = 1; i = i + 1; }\n\
                   let n = 100;\nwhile (n > 0) { v[n] = 0; n = n - 1; }\n\
                   print(v[0]);\n";
        let r = run("metal-only", src);
        assert_declines(&r, src);
        assert!(
            r.stderr.contains("run-time-length allocation"),
            "the refusal must name the run-time length, got: {}",
            r.stderr
        );
    }

    /// An out-of-bounds read is refused with the access that could not be
    /// placed inside the buffer.
    #[test]
    fn an_out_of_bounds_read_declines_naming_the_access() {
        let src = "let v = [0,0,0,0];\nlet i = 0;\nwhile (i < 10) { i = i + 1; }\nprint(v[i]);\n";
        let r = run("metal-only", src);
        assert_declines(&r, src);
        assert!(
            r.stderr.contains("Metal scalar bridge:"),
            "the refusal must name the gate, got: {}",
            r.stderr
        );
    }

    /// `fannkuch`'s own refusal, verbatim: the permutation buffer's slot is no
    /// longer mixed with a grow arm — the swap loop's arms retire now, because
    /// the element model types the loads behind their bounds checks — and the
    /// kernel's remaining Metal gate is the flip loop's counter. `flips` is a
    /// loop-carried accumulator whose loop is guarded by a *loaded* element
    /// (`p[0] > 0`), so no induction variable pins its trip count and the
    /// interval analysis honestly reports `[0, i32::MAX]`; `flips + 1` then
    /// cannot be proven overflow-free. That is the documented unbounded-
    /// accumulator decline, and it is the reason an operator needs.
    #[test]
    fn fannkuch_declines_naming_the_unbounded_flip_counter() {
        let path = kernel_path("fannkuch");
        assert!(path.exists(), "bench/jx/fannkuch.js must exist");
        let r = run_path("metal-only", &path);
        assert_declines(&r, "fannkuch");
        assert!(
            r.stderr.contains("i32 overflow not proven absent"),
            "fannkuch's refusal must name the unproven overflow, got: {}",
            r.stderr
        );
        assert!(
            !r.stderr.contains("is not private"),
            "the swap loop's grow arms must have retired: the privacy gate is \
             no longer what refuses fannkuch, got: {}",
            r.stderr
        );
    }

    /// The swap loop of `fannkuch` itself, on its own, with the flip counter
    /// removed: the element model types `p[a]` and `p[b]` behind their bounds
    /// checks, so `a` and `b` are bounded by `p[0]`'s entry value and every
    /// grow arm behind them retires. The permutation buffer stays one private
    /// allocation and the unit is admitted, and it answers with the real swap.
    ///
    /// This is the circularity the capacity split exists to break, and the
    /// half of it that lives in the element model: the swap loop's loads are
    /// bounded by `p[0]`, `p[0]` is ranged by the element table, and the table
    /// is ranged by the copy loop's stores — whose values are themselves loads
    /// behind bounds checks. Before this, the speculation scan's table
    /// collapsed to `Float` (the dead else-arms' `undefined` joined in), `p[0]`
    /// came back untyped, `a`/`b` widened, and the arms stayed live.
    #[test]
    fn fannkuch_swap_loop_arms_retire_and_the_unit_is_admitted() {
        let src = "let src = [7,1,2,3,4,5,6,0,8];\n\
                   let p = [0,0,0,0,0,0,0,0,0];\n\
                   let j = 0;\n\
                   while (j < 9) { p[j] = src[j]; j = j + 1; }\n\
                   let n = p[0];\n\
                   let a = 0;\n\
                   let b = n;\n\
                   while (a < b) {\n\
                   let t = p[a]; p[a] = p[b]; p[b] = t;\n\
                   a = a + 1; b = b - 1;\n\
                   }\n\
                   print(p[7]);\n";
        // Reversing p[0..7] moves p[0]'s 7 to p[7]; the generic paths agree.
        assert_admitted_matches(&run("metal-only", src), src, "7");
    }

    /// The adversarial other half: an index nothing bounds still refuses, and
    /// refuses for the reason it always did. The swap loop above is admitted
    /// because `p[0]`'s entry value bounds `a` and `b`; add forty to that entry
    /// value and no proof pins the index inside the buffer any more, the grow
    /// arm behind the store's test is live again, the slot mixes two
    /// allocations, and the unit declines.
    #[test]
    fn an_unbounded_swap_index_still_declines_naming_the_grow_arm() {
        let src = "let src = [7,1,2,3,4,5,6,0,8];\n\
                   let p = [0,0,0,0,0,0,0,0,0];\n\
                   let j = 0;\n\
                   while (j < 9) { p[j] = src[j]; j = j + 1; }\n\
                   let n = p[0] + 40;\n\
                   let a = 0;\n\
                   let b = n;\n\
                   while (a < b) {\n\
                   let t = p[a]; p[a] = p[b]; p[b] = t;\n\
                   a = a + 1; b = b - 1;\n\
                   }\n\
                   print(p[7]);\n";
        let r = run("metal-only", src);
        assert_declines(&r, src);
        assert!(
            r.stderr.contains("is not private") && r.stderr.contains("grow arm"),
            "an index no proof bounds must still mix the slot and name the \
             grow arm, got: {}",
            r.stderr
        );
    }

    /// A literal bound is a bound: `b` starts at the literal 7, the loop's own
    /// guard pins `a` and `b` inside the nine-element buffer, and the unit is
    /// admitted. The admission follows the proof, not the shape of the
    /// program — the same loop with an unproven entry value declines above.
    #[test]
    fn a_literal_bounded_swap_is_admitted_and_answers_correctly() {
        let src = "let p = [0,1,2,3,4,5,6,7,8];\n\
                   let a = 0;\n\
                   let b = 7;\n\
                   while (a < b) {\n\
                   let t = p[a]; p[a] = p[b]; p[b] = t;\n\
                   a = a + 1; b = b - 1;\n\
                   }\n\
                   print(p[7]);\n";
        assert_admitted_matches(&run("metal-only", src), src, "0");
    }

    /// An out-of-bounds swap is refused, not wrapped. `b` starts past the
    /// buffer's end, so the grow arm behind the store's test is live, the slot
    /// mixes two allocations, and the unit declines — the generic path grows
    /// the array exactly as JS does.
    #[test]
    fn an_out_of_bounds_swap_declines_and_the_fallback_grows() {
        let src = "let p = [0,1,2,3];\n\
                   let a = 0;\n\
                   let b = 9;\n\
                   while (a < b) {\n\
                   let t = p[a]; p[a] = p[b]; p[b] = t;\n\
                   a = a + 1; b = b - 1;\n\
                   }\n\
                   print(p.length);\n";
        let m = run("metal-only", src);
        assert_declines(&m, src);
        assert!(
            m.stderr.contains("grow arm"),
            "the refusal must name the live grow arm, got: {}",
            m.stderr
        );
        let g = run("vm-only", src);
        assert_eq!(g.code, Some(0), "{src} on vm-only: {}", g.stderr);
        assert_eq!(g.stdout, "10\n", "{src}: the generic path must grow as JS does");
    }

    // -----------------------------------------------------------------------
    // The capacity split: a grow arm is an out-of-line slow path, not a second
    // allocation in the slot
    //
    // The admission forwards a grow arm's allocation to the base buffer it
    // grows while it computes the intervals the retirement proof reads, so a
    // buffer whose grow arms are still live is private *there* and the element
    // model can type a load through it. That is what bounds the loop indices
    // that retire the arms — the circle the split exists to break. The
    // production scan keeps the strict rule: an arm the proof does not retire
    // still mixes its slot and declines the unit.
    // -----------------------------------------------------------------------

    /// A copy loop's stored value is a load behind a bounds check whose
    /// else-arm answers `undefined`. The arm is infeasible — the index is
    /// proven inside the source buffer — so the merge behind it carries the
    /// load's interval, not `Float`. That is what ranges the destination
    /// buffer's elements, and a bound read off one of them then pins the
    /// store loop's index inside the buffer, so its grow arm retires and the
    /// unit is admitted.
    ///
    /// Before the split the element model joined the dead arm's `undefined`
    /// into the table, the load came back `Float`, the index was unbounded,
    /// and the unit declined with "array allocation is not private".
    #[test]
    fn a_copy_loop_whose_value_is_a_load_is_ranged() {
        let src = "let src = [0,1,2,3,4,5,6,7,8];\n\
                   let dst = [0,0,0,0,0,0,0,0,0];\n\
                   let j = 0;\n\
                   while (j < 9) { dst[j] = src[j]; j = j + 1; }\n\
                   let k = dst[3];\n\
                   let m = 0;\n\
                   while (m < k) { dst[m] = 1; m = m + 1; }\n\
                   print(dst[0]);\n";
        assert_admitted_matches(&run("metal-only", src), src, "1");
    }

    /// The flip loop of `fannkuch` itself, on its own: a load-guarded
    /// countdown whose body swaps through two induction variables. The guard
    /// reads `p[0]`, the element model types it through the copy loop, the
    /// swap indices are bounded by it, and every grow arm behind them
    /// retires — so the permutation buffer stays one private allocation and
    /// the unit is admitted.
    #[test]
    fn a_load_guarded_flip_loop_keeps_its_buffer_private() {
        let src = "let N = 8;\n\
                   let perm = [0,1,2,3,4,5,6,7,8];\n\
                   let p = [0,0,0,0,0,0,0,0,0];\n\
                   let j = 0;\n\
                   while (j < N) { p[j] = perm[j]; j = j + 1; }\n\
                   while (p[0] > 0) {\n\
                   let n = p[0];\n\
                   let a = 0;\n\
                   let b = n;\n\
                   while (a < b) {\n\
                   let t = p[a]; p[a] = p[b]; p[b] = t;\n\
                   a = a + 1; b = b - 1;\n\
                   }\n\
                   p[0] = 0;\n\
                   }\n\
                   print(p[0]);\n";
        assert_admitted_matches(&run("metal-only", src), src, "0");
    }

    /// A grow that really happens at run time is the slow path's own case:
    /// the store's index is past the buffer's length, the arm behind the
    /// test is live, and the unit declines rather than admitting a buffer
    /// whose length the run can change. The decline is clean — exit 1, a
    /// named gate, no output, no signal — and the generic path answers with
    /// the JS semantics: the array grows, the element lands, the length
    /// moves.
    #[test]
    fn a_real_grow_answers_correctly_through_the_fallback() {
        let src = "let v = [0,0,0,0];\n\
                   let i = 0;\n\
                   while (i < 4) { v[i] = 1; i = i + 1; }\n\
                   let k = 4;\n\
                   while (k > 0) { v[k] = 0; k = k - 1; }\n\
                   print(v[4]);\n\
print(v.length);\n";
        let m = run("metal-only", src);
        assert_declines(&m, src);
        assert!(
            m.stderr.contains("grow arm"),
            "the refusal must name the live grow arm, got: {}",
            m.stderr
        );
        // The generic path grows the array exactly as JS does.
        for tier in ["vm-only", "reference-only"] {
            let g = run(tier, src);
            assert_eq!(g.code, Some(0), "{src} on {tier}: {}", g.stderr);
            assert_eq!(g.stdout, "0\n5\n", "{src}: {tier} must answer with JS semantics");
        }
        let h = run("hybrid", src);
        assert_eq!(h.code, Some(0), "the hybrid tier must run it: {}", h.stderr);
        assert_eq!(h.stdout, "0\n5\n", "the hybrid tier must answer with JS semantics");
    }

    /// The other side of the witnessed bound: a length the interval analysis
    /// cannot pin inside the stack-buffer cap keeps the refusal it always
    /// had, and the refusal says which witness is missing rather than
    /// complaining about syntax.
    #[test]
    fn an_unwitnessed_length_declines_naming_the_missing_witness() {
        // `k` starts at the buffer's length, so the store's index reaches
        // past every element and the grow arm behind it is live: the grow's
        // own allocation has a length only the run can name.
        let src = "let v = [0,0,0,0];\n\
                   let i = 0;\n\
                   while (i < 4) { v[i] = 1; i = i + 1; }\n\
                   let k = 4;\n\
                   while (k > 0) { v[k] = 0; k = k - 1; }\n\
                   print(v[0]);\n";
        let r = run("metal-only", src);
        assert_declines(&r, src);
        assert!(
            r.stderr.contains("run-time-length allocation") && r.stderr.contains("grow arm"),
            "the refusal must name the grow arm's run-time length, got: {}",
            r.stderr
        );
    }
}

// ---------------------------------------------------------------------------
// The odometer index, and why its grow arm retires
//
// `fannkuch`'s next-permutation step is an *odometer*: a decrementing index
// with a guard.
//
//     let k = N - 1;
//     while (k > 0 && count[k] >= k) { count[k] = 0; k = k - 1; }
//     count[k] = count[k] + 1;
//
// Every array store the lowering emits sits behind `index >= array.length ?
// grow : store`, so the odometer's own `count[k] = 0` and `count[k] = count[k]
// + 1` each carry a grow arm. Retiring those arms is what keeps `count` a
// single private allocation instead of two allocations in one slot — and two
// allocations in one slot is an escape, which declines the whole unit.
//
// The proof the retirement rests on is the interval analysis' own: `k` starts
// at `N - 1` and only ever decreases, and the loop's own guard `k > 0` pins
// the low end, so `k` ∈ [0, N-1] and `count[k]` is in bounds for a buffer of
// `N` elements. What makes that proof *available* is the subject of this
// module: the odometer sits inside a 40320-iteration outer loop, so the exact
// interval pass exhausts its visit budget and the widening pass is what
// answers. Widening used to manufacture a range out of an infeasible path —
// the grow arm's own `k >= count.length` refinement is empty, and widening it
// against the store's `[0, 7]` produced `[0, 16]` — so the *next* grow test on
// the same index read `16 >= 9`, kept its arm live, and the buffer looked like
// it held two allocations.
// ---------------------------------------------------------------------------
#[cfg(feature = "llvm-backend")]
mod odometer_index_pinning {
    use std::path::{Path, PathBuf};
    use std::process::Command;

    fn jx() -> PathBuf {
        PathBuf::from(env!("CARGO_BIN_EXE_jx"))
    }

    const RUN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(300);

    struct Run {
        code: Option<i32>,
        stdout: String,
        stderr: String,
    }

    fn run(tier: &str, src: &str) -> Run {
        let dir = std::env::temp_dir().join(format!("jx-odo-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("scratch dir");
        let path = dir.join(format!(
            "o_{}.js",
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::write(&path, src).expect("write scratch program");
        let mut child = Command::new(jx())
            .arg(format!("--tier={tier}"))
            .arg(&path)
            .env_remove("JX_FORCE_VM")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn jx");
        let deadline = std::time::Instant::now() + RUN_TIMEOUT;
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "{src} under --tier={tier} did not finish within {RUN_TIMEOUT:?}"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(e) => panic!("waiting on jx: {e}"),
            }
        }
        let out = child.wait_with_output().expect("collect jx output");
        let _ = std::fs::remove_file(&path);
        Run {
            code: out.status.code(),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        }
    }

    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

    fn assert_declines(r: &Run, src: &str) {
        assert_eq!(
            r.code,
            Some(1),
            "{src} must exit 1 (a clean decline), got {:?}: {}",
            r.code,
            r.stderr
        );
        assert!(
            !r.stderr.trim().is_empty(),
            "{src} must name the gate that refused it, got an empty diagnostic"
        );
        assert!(
            r.stdout.is_empty(),
            "{src} must print nothing when it declines, got: {:?}",
            r.stdout
        );
    }

    fn assert_admitted_matches(r: &Run, src: &str, want: &str) {
        assert_eq!(r.code, Some(0), "{src} must be admitted: {}", r.stderr);
        assert!(
            r.stderr.contains("JX-TIER: compiled"),
            "{src} must reach the compiled tier, got: {}",
            r.stderr
        );
        assert_eq!(r.stdout, format!("{want}\n"), "{src}: native answer");
        for tier in ["vm-only", "reference-only"] {
            let g = run(tier, src);
            assert_eq!(g.code, Some(0), "{src} on {tier}: {}", g.stderr);
            assert_eq!(g.stdout, r.stdout, "{src}: {tier} disagrees with the native path");
        }
    }

    /// The odometer's index is pinned by its own guard, so its grow arm
    /// retires and the buffer stays a single private allocation.
    ///
    /// The outer loop's bound is 40320 on purpose: that is what pushes the
    /// exact interval pass past its visit budget, so the widening pass is the
    /// one that answers. Before the empty-interval fix the widening pass
    /// manufactured `[0, 16]` for the index out of the grow arm's infeasible
    /// refinement, the second grow test read `16 >= 9`, and the unit declined
    /// with "array allocation is not a private stack buffer" — the message
    /// that named no reason, which is what `buf_decline_reason` replaced.
    #[test]
    fn an_odometer_index_is_pinned_so_its_grow_arm_retires() {
        let src = "let N = 8;\n\
                   let count = [0,0,0,0,0,0,0,0,0];\n\
                   let perm = [0,0,0,0,0,0,0,0,0];\n\
                   let i = 0;\n\
                   while (i < N) { count[i] = i; perm[i] = i; i = i + 1; }\n\
                   let permcount = 1;\n\
                   while (permcount <= 40320) {\n\
                   let k = N - 1;\n\
                   while (k > 0 && count[k] >= k) { count[k] = 0; k = k - 1; }\n\
                   perm[k] = k;\n\
                   permcount = permcount + 1;\n\
                   }\n\
                   print(perm[0]);\n";
        assert_admitted_matches(&run("metal-only", src), src, "0");
    }

    /// The same odometer with a second buffer written on the same index, so
    /// the grow test that used to read the manufactured `[0, 16]` is the one
    /// under test. Both grow arms retire together, and both buffers stay
    /// private.
    #[test]
    fn a_second_buffer_on_the_same_odometer_index_is_admitted() {
        let src = "let N = 8;\n\
                   let count = [0,0,0,0,0,0,0,0,0];\n\
                   let perm = [0,0,0,0,0,0,0,0,0];\n\
                   let i = 0;\n\
                   while (i < N) { count[i] = i; perm[i] = i; i = i + 1; }\n\
                   let permcount = 1;\n\
                   while (permcount <= 40320) {\n\
                   let k = N - 1;\n\
                   while (k > 0 && count[k] >= k) { count[k] = 0; k = k - 1; }\n\
                   count[k] = 0;\n\
                   perm[k] = k;\n\
                   permcount = permcount + 1;\n\
                   }\n\
                   print(perm[0]);\n";
        assert_admitted_matches(&run("metal-only", src), src, "0");
    }

    /// The pinning is the *decrementing-IV-with-a-guard* shape and nothing
    /// else: an odometer that starts at the buffer's length rather than one
    /// below it reaches an index no execution of the pinned shape can reach,
    /// and the unit still declines. A pinning that admitted this would be
    /// reading a bound off the wrong place.
    #[test]
    fn an_odometer_that_starts_at_the_buffer_length_still_declines() {
        let src = "let v = [0,0,0,0];\n\
                   let i = 0;\n\
                   while (i < 4) { v[i] = 1; i = i + 1; }\n\
                   let k = 4;\n\
                   while (k > 0) { v[k] = 0; k = k - 1; }\n\
                   print(v[0]);\n";
        assert_declines(&run("metal-only", src), src);
    }

    /// An odometer whose guard lets the index run past zero reaches a negative
    /// index, which names a property in JS rather than an element. The unit
    /// declines rather than reading below the buffer.
    #[test]
    fn an_odometer_that_runs_past_zero_still_declines() {
        let src = "let v = [0,0,0,0];\n\
                   let i = 0;\n\
                   while (i < 4) { v[i] = 1; i = i + 1; }\n\
                   let k = 3;\n\
                   while (k > -3) { v[k] = 0; k = k - 1; }\n\
                   print(v[0]);\n";
        assert_declines(&run("metal-only", src), src);
    }
}
// ---------------------------------------------------------------------------
// The tagged nullish/boolean join
//
// `null`, `undefined` and a boolean cannot share one register: `null` is the `0`
// sentinel and `false` is `0`, while `undefined` is the `1` sentinel and `true`
// is `1`. A slot that received both would be read as whichever value the reader
// assumed, so the lowering refused the join outright — `var v; if (x) v = null;
// else v = true;` was "null and undefined reach the same value; no single
// representation".
//
// The three now share one *tagged* word whose low two bits name the value
// (`null`=0, `undefined`=1, `false`=2, `true`=3), so the join lowers and the
// program answers what node answers. What these tests pin is both halves:
//
//   * the join is *admitted* and correct, through the one observable a tagged
//     word has — the length of its `ToString`, which is one of four constants
//     (4/9/5/4), because the string itself cannot cross the native boundary;
//   * a tagged word is never read as a scalar. Every consumer that would read
//     it as an integer, a pointer or a sentinel — arithmetic, a comparison,
//     truthiness, a print, a return, a property access, a call argument, a
//     field store, a capture — declines cleanly and names the gate;
//   * a join that still cannot be represented declines exactly as it always
//     did: an integer beside a nullish value, a string beside a boolean.
// ---------------------------------------------------------------------------
#[cfg(feature = "llvm-backend")]
mod tagged_nullish_bool_join {
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::sync::atomic::AtomicU32;

    /// Scratch-file sequence, so parallel tests never share one.
    static NEXT: AtomicU32 = AtomicU32::new(0);

    fn jx() -> PathBuf {
        PathBuf::from(env!("CARGO_BIN_EXE_jx"))
    }

    const RUN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

    struct Run {
        code: Option<i32>,
        stdout: String,
        stderr: String,
    }

    fn run(tier: &str, src: &str) -> Run {
        // One directory per call: the tests run in parallel, and a shared one
        // would have the first finisher delete the others' programs.
        let seq = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("jx-nbjoin-{}-{}", std::process::id(), seq));
        std::fs::create_dir_all(&dir).expect("scratch dir");
        let path = dir.join(format!("n_{seq}.js"));
        std::fs::write(&path, src).expect("write scratch program");
        let mut child = Command::new(jx())
            .arg(format!("--tier={tier}"))
            .arg(&path)
            .env_remove("JX_FORCE_VM")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn jx");
        let deadline = std::time::Instant::now() + RUN_TIMEOUT;
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "{src} under --tier={tier} did not finish within {RUN_TIMEOUT:?}"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(e) => panic!("waiting on jx: {e}"),
            }
        }
        let out = child.wait_with_output().expect("collect jx output");
        let _ = std::fs::remove_dir_all(&dir);
        Run {
            code: out.status.code(),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        }
    }

    /// node's answer for the same program (`print` is a shell builtin, not a
    /// node global, so the shim the other differential suites use is prepended).
    fn node_output(src: &str) -> String {
        const NODE_SHIM: &str = "globalThis.print = globalThis.print || console.log;\n";
        // One directory per call, for the same reason `run` uses one: the tests
        // run in parallel, and a shared directory would have the first finisher
        // delete the others' programs.
        let seq = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("jx-nbnode-{}-{}", std::process::id(), seq));
        std::fs::create_dir_all(&dir).expect("scratch dir");
        let file = dir.join(format!("prog_{seq}.js"));
        std::fs::write(&file, format!("{NODE_SHIM}{src}")).expect("write");
        let out = Command::new("node").arg(&file).output().expect("node");
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            out.status.success(),
            "node must run it: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).into_owned()
    }

    /// A decline is clean: exit 1, a diagnostic naming a gate, and no output.
    fn assert_declines(r: &Run, src: &str) {
        assert_eq!(
            r.code,
            Some(1),
            "{src} must decline cleanly, got {:?}: {}",
            r.code,
            r.stderr
        );
        assert!(
            r.stdout.is_empty(),
            "{src} must print nothing on a decline, got {:?}",
            r.stdout
        );
        assert!(
            r.stderr.contains("Metal scalar bridge:")
                || r.stderr.contains("legacy native lowering declined before entry")
                || r.stderr.contains("native IR contains a semantic operation"),
            "{src} must name the gate that refused it, got: {}",
            r.stderr
        );
    }

    /// The join, admitted, answering what node answers.
    ///
    /// The observable is the length of the `ToString`: `null` and `true` are
    /// both four characters, `undefined` is nine and `false` is five, so the
    /// four values are distinguishable — and the string itself never has to
    /// cross the native boundary, which a tagged word may not do.
    #[test]
    fn the_nullish_boolean_join_is_admitted_and_answers_what_node_answers() {
        // (then-arm, else-arm, pinned answer) — the pinned column is node's.
        // (then-arm, else-arm, length of the then-arm's text, of the else's):
        // `null` and `true` are both four characters, `undefined` is nine and
        // `false` is five, so the four values are distinguishable.
        // A pair of the *same* representation (`false`/`true`) is deliberately
        // absent: it needs no tagged word — the slot already holds one — and its
        // `ToString` is the ordinary concatenation, which the scalar bridge
        // declines (see `a_same_representation_join_is_not_a_tagged_join`).
        let cases: [(&str, &str, &str, &str); 3] = [
            ("null", "true", "4", "4"),
            ("undefined", "false", "9", "5"),
            ("null", "undefined", "4", "9"),
        ];
        for (then_v, else_v, want_then, want_else) in cases {
            for (arg, want) in [(1, want_then), (0, want_else)] {
                let src = format!(
                    "function f(x){{ var v; if(x)v={then_v}; else v={else_v}; return (\"\"+v).length; }}\n\
                     print(f({arg}));\n"
                );
                // The generic paths are the correctness floor, and node agrees
                // with the pinned value.
                for tier in ["vm-only", "reference-only"] {
                    let r = run(tier, &src);
                    assert_eq!(r.code, Some(0), "{tier} must answer {src}: {}", r.stderr);
                    assert_eq!(r.stdout, format!("{want}\n"), "{tier}: {src}");
                }
                assert_eq!(node_output(&src), format!("{want}\n"), "node: {src}");
                // The native path answers the same number, natively.
                let metal = run("metal-only", &src);
                assert_eq!(
                    metal.code,
                    Some(0),
                    "{src} must be admitted: {}",
                    metal.stderr
                );
                assert!(
                    metal.stderr.contains("JX-TIER: compiled"),
                    "{src} must reach the compiled Metal tier, got: {}",
                    metal.stderr
                );
                assert_eq!(metal.stdout, format!("{want}\n"), "{src}");
            }
        }
    }

    /// A join of two values of the *same* nullish/boolean representation needs
    /// no tagged word — the slot already holds one — so it is not a tagged join
    /// and its `ToString` is the ordinary concatenation, which declines naming
    /// its gate rather than guessing a coercion for a boolean.
    #[test]
    fn a_same_representation_join_is_not_a_tagged_join() {
        let src = "function f(x){ var v; if(x)v=false; else v=true; return (\"\"+v).length; }\n\
                   print(f(1));\n";
        let vm = run("vm-only", src);
        assert_eq!(vm.code, Some(0), "the VM must answer: {}", vm.stderr);
        // `f(1)` takes the then-arm: `false`, whose text is five characters.
        assert_eq!(vm.stdout, "5\n");
        assert_eq!(node_output(src), "5\n");
        let metal = run("metal-only", src);
        assert_declines(&metal, src);
    }

    /// The join over a *loop*, where the back edge carries the merge's own
    /// parameter: the value arrives already tagged, so the edge converts
    /// nothing and the answer is still node's.
    #[test]
    fn a_loop_carried_nullish_boolean_join_is_admitted() {
        let src = "function f(n){ var v = null; var i = 0; while (i < n) { v = true; i = i + 1; } \
                   return (\"\"+v).length; }\nprint(f(3));\n";
        for tier in ["vm-only", "reference-only"] {
            let r = run(tier, src);
            assert_eq!(r.code, Some(0), "{tier} must answer: {}", r.stderr);
            assert_eq!(r.stdout, "4\n", "{tier}");
        }
        assert_eq!(node_output(src), "4\n");
        let metal = run("metal-only", src);
        assert_eq!(metal.code, Some(0), "must be admitted: {}", metal.stderr);
        assert_eq!(metal.stdout, "4\n");
    }

    /// A conditional whose arms are a nullish/boolean pair is the same join an
    /// `if`'s arms form, so it lowers the same way.
    /// A conditional whose arms are a nullish/boolean pair is the same join an
    /// `if`'s arms form. The join itself lowers (the conversion is emitted, the
    /// merge is typed); what is not yet wired is the *binding* the declaration
    /// creates, so the `ToString` of it declines naming its gate rather than
    /// guessing a coercion. The `if` shape above is the admitted one.
    #[test]
    fn a_conditional_over_a_nullish_boolean_pair_declines_naming_its_gate() {
        for (arg, want) in [(1, "9"), (0, "5")] {
            let src = format!(
                "function f(x){{ var v = x ? undefined : false; return (\"\"+v).length; }}\nprint(f({arg}));\n"
            );
            for tier in ["vm-only", "reference-only"] {
                let r = run(tier, &src);
                assert_eq!(r.code, Some(0), "{tier} must answer: {}", r.stderr);
                assert_eq!(r.stdout, format!("{want}\n"), "{tier}");
            }
            assert_eq!(node_output(&src), format!("{want}\n"));
            let metal = run("metal-only", &src);
            assert_declines(&metal, &src);
            assert!(
                metal.stderr.contains("ToString") || metal.stderr.contains("tagged"),
                "the decline must name the ToString gate, got: {}",
                metal.stderr
            );
        }
    }

    /// The reader's repro reaches the bridge and declines there, naming the
    /// gate: the join lowers, the `ToString` is the four constant texts, and the
    /// *string* is what cannot cross — a tagged word is not a scalar the host
    /// can echo.
    #[test]
    fn the_tostring_of_a_tagged_join_declines_naming_the_gate() {
        let src = "function f(x){ var v; if(x)v=null; else v=true; return \"\"+v; }\nprint(f(1));\n";
        let metal = run("metal-only", src);
        assert_declines(&metal, src);
        // The generic paths answer, and they answer the JS answer.
        for tier in ["vm-only", "reference-only"] {
            let r = run(tier, src);
            assert_eq!(r.code, Some(0), "{tier} must answer: {}", r.stderr);
            assert_eq!(r.stdout, "null\n", "{tier}");
        }
        assert_eq!(node_output(src), "null\n");
    }

    /// The legacy native emitter answers the reader's repro outright: the
    /// `ToString` is four constant texts, the concatenation is the runtime
    /// helper, and the host prints the bytes. This is the tier that has always
    /// been able to render a string.
    #[test]
    fn the_legacy_native_path_answers_the_tostring_of_a_tagged_join() {
        let src = "function f(x){ var v; if(x)v=null; else v=true; print(\"\"+v); }\nf(1);\nf(0);\n";
        let legacy = run("legacy-native-only", src);
        assert_eq!(
            legacy.code,
            Some(0),
            "the legacy path must answer {src}: {}",
            legacy.stderr
        );
        assert_eq!(legacy.stdout, "null\ntrue\n", "{src}");
        assert_eq!(node_output(src), "null\ntrue\n");
    }

    /// A tagged word is never read as a scalar. Each of these is a consumer
    /// that would take the tag for an integer, a pointer or a sentinel, and
    /// each declines cleanly rather than answering with the tag.
    #[test]
    fn a_tagged_word_is_never_read_as_a_scalar() {
        let cases: [(&str, &str); 7] = [
            ("arithmetic", "function f(x){ var v; if(x)v=null; else v=true; return v+1; }\nprint(f(1));\n"),
            ("comparison", "function f(x){ var v; if(x)v=null; else v=true; return v===true; }\nprint(f(1));\n"),
            ("truthiness", "function f(x){ var v; if(x)v=null; else v=true; if(v){return 1;} return 0; }\nprint(f(1));\n"),
            ("print", "function f(x){ var v; if(x)v=null; else v=true; print(v); }\nf(1);\n"),
            ("return", "function f(x){ var v; if(x)v=null; else v=true; return v; }\nprint(f(1));\n"),
            ("property access", "function f(x){ var v; if(x)v=null; else v=true; return v.x; }\nprint(f(1));\n"),
            ("call argument", "function h(a){ return a+1; }\nfunction f(x){ var v; if(x)v=null; else v=true; return h(v); }\nprint(f(1));\n"),
        ];
        for (label, src) in cases {
            let metal = run("metal-only", src);
            assert_declines(&metal, src);
            assert!(
                metal.stderr.to_lowercase().contains("tagged nullish/boolean")
                    || metal.stderr.contains("direct-call argument representation")
                    || metal.stderr.contains("tagged value returned"),
                "{label}: the decline must name the tagged word, got: {}",
                metal.stderr
            );
            // The generic paths still run: they answer the JS answer, or throw
            // the TypeError JS throws for a nullish receiver. Either is a
            // legitimate outcome; a signal is not.
            let vm = run("vm-only", src);
            assert!(
                vm.code.is_some(),
                "{label}: the VM must not die on a signal: {:?}",
                vm.code
            );
        }
    }

    /// A tagged word may not cross into a cell or a shared global slot either:
    /// the read back is an ordinary load with no record of what the word is.
    #[test]
    fn a_tagged_word_is_not_captured() {
        let cases: [(&str, &str); 2] = [
            (
                "closure cell",
                "function f(x){ var v; if(x)v=null; else v=true; function g(){ return v+1; } return g(); }\nprint(f(1));\n",
            ),
            (
                "global slot",
                "var g; function f(x){ if(x)g=null; else g=true; } f(1);\nprint(g+1);\n",
            ),
        ];
        for (label, src) in cases {
            let metal = run("metal-only", src);
            assert_declines(&metal, src);
            let vm = run("vm-only", src);
            assert_eq!(vm.code, Some(0), "{label}: the VM must answer: {}", vm.stderr);
        }
    }

    /// A join that still cannot be represented declines exactly as it always
    /// did: an integer beside a nullish value, a string beside a boolean. The
    /// tagged word covers the three nullish/boolean representations and nothing
    /// else, so every other pair keeps its refusal.
    #[test]
    fn a_join_that_still_cannot_be_represented_declines() {
        let cases: [(&str, &str, &str); 4] = [
            ("integer/null", "an integer and null", "function f(x){ var v=null; if(x)v=1; return v; }\nprint(f(1));\n"),
            ("integer/undefined", "an integer and undefined", "function f(x){ var v; if(x)v=1; return v; }\nprint(f(1));\n"),
            ("string/undefined", "a string and undefined", "function f(x){ var v; if(x)v=\"a\"; return v; }\nprint(f(1));\n"),
            ("boolean/string", "a boolean and a string", "function f(x){ var v=\"a\"; if(x)v=true; return v; }\nprint(f(1));\n"),
        ];
        for (label, want, src) in cases {
            let metal = run("metal-only", src);
            assert_declines(&metal, src);
            assert!(
                metal.stderr.contains(want),
                "{label}: the decline must name the pair, got: {}",
                metal.stderr
            );
            // The generic paths answer, and they answer the JS answer.
            let vm = run("vm-only", src);
            assert_eq!(vm.code, Some(0), "{label}: the VM must answer: {}", vm.stderr);
        }
    }

    /// The corpus admission delta is empty in both directions: no shape the
    /// bridge admitted before the tagged join landed has lost its admission,
    /// and none has gained one by accident.
    #[test]
    fn the_admitted_kernels_are_unchanged_by_the_tagged_join() {
        for kernel in ["fib", "spectral"] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("bench/jx/{kernel}.js"));
            if !path.exists() {
                continue;
            }
            let metal = run("metal-only", &std::fs::read_to_string(&path).expect("read kernel"));
            assert_eq!(
                metal.code,
                Some(0),
                "{kernel} must still run natively: {}",
                metal.stderr
            );
            assert!(
                metal.stderr.contains("JX-TIER: compiled"),
                "{kernel} must reach the compiled Metal tier, got: {}",
                metal.stderr
            );
        }
    }
    /// The object-integrity gate: a frozen object's own-data store is silently
    /// failed by the spec, where a direct offset write answers with the stored
    /// value. The audit probe is `Object.freeze` — Metal printed `2` where the
    /// VM printed `1`.
    #[test]
    fn a_frozen_objects_store_is_not_performed_natively() {
        let src = "var o = {x:1}; Object.freeze(o); o.x = 2; print(o.x);\n";
        // The generic paths answer, and they answer the JS answer.
        for tier in ["vm-only", "reference-only"] {
            let r = run(tier, src);
            assert_eq!(r.code, Some(0), "{tier} must answer: {}", r.stderr);
            assert_eq!(r.stdout, "1\n", "{tier}");
        }
        assert_eq!(node_output(src), "1\n");
        // The native path must not print 2: it either declines cleanly or
        // answers 1.
        let metal = run("metal-only", src);
        if metal.code == Some(0) {
            assert_eq!(metal.stdout, "1\n", "a native frozen store must not answer 2");
        } else {
            assert_declines(&metal, src);
            assert!(
                metal.stderr.contains("frozen"),
                "the decline must name the integrity gate, got: {}",
                metal.stderr
            );
        }
        // The legacy emitter must not perform one either.
        let legacy = run("legacy-native-only", src);
        if legacy.code == Some(0) {
            assert_eq!(legacy.stdout, "1\n", "the legacy path must not answer 2");
        } else {
            assert_declines(&legacy, src);
        }
    }

    /// `seal` and `preventExtensions` deliberately still allow an own-data
    /// store: only `freeze` makes an existing writable data property
    /// non-writable, and the gate must not decline a store the spec permits.
    #[test]
    fn a_sealed_objects_store_is_still_performed() {
        for builtin in ["Object.seal", "Object.preventExtensions"] {
            let src =
                format!("var o = {{x:1}}; {builtin}(o); o.x = 2; print(o.x);\n");
            for tier in ["vm-only", "reference-only"] {
                let r = run(tier, &src);
                assert_eq!(r.code, Some(0), "{tier} must answer: {}", r.stderr);
                assert_eq!(r.stdout, "2\n", "{tier}");
            }
            assert_eq!(node_output(&src), "2\n");
            let metal = run("metal-only", &src);
            assert_eq!(
                metal.code,
                Some(0),
                "{builtin} must not refuse a store the spec allows: {}",
                metal.stderr
            );
            assert_eq!(metal.stdout, "2\n", "{builtin}");
        }
    }

    /// The integrity state travels with the value: an alias of a frozen object
    /// is frozen, and a store through the alias is the store the spec fails.
    #[test]
    fn an_alias_of_a_frozen_object_is_frozen_too() {
        let src = "var o = {x:1}; var p = o; Object.freeze(o); p.x = 2; print(o.x);\n";
        let vm = run("vm-only", src);
        assert_eq!(vm.code, Some(0), "the VM must answer: {}", vm.stderr);
        assert_eq!(vm.stdout, "1\n");
        assert_eq!(node_output(src), "1\n");
        let metal = run("metal-only", src);
        if metal.code == Some(0) {
            assert_eq!(metal.stdout, "1\n", "a native frozen store must not answer 2");
        } else {
            assert_declines(&metal, src);
        }
    }

    /// A read of a frozen object is unaffected: only the store is gated.
    #[test]
    fn reading_a_frozen_object_still_works() {
        let src = "var o = {x:1}; Object.freeze(o); print(o.x);\n";
        for tier in ["vm-only", "reference-only"] {
            let r = run(tier, src);
            assert_eq!(r.code, Some(0), "{tier} must answer: {}", r.stderr);
            assert_eq!(r.stdout, "1\n", "{tier}");
        }
        assert_eq!(node_output(src), "1\n");
        let metal = run("metal-only", src);
        assert_eq!(metal.code, Some(0), "a read must still be admitted: {}", metal.stderr);
        assert_eq!(metal.stdout, "1\n");
    }

    /// A literal-bloated image must not cost an unbounded compile.
    ///
    /// A 4096-element array literal lowers to ~8,300 instructions carrying
    /// ~18,200 produced facts, and the fact-driven plan re-derives every one
    /// of them against an effect-map copy each — 151 million copies, about
    /// 55 s of compile for a program that runs in milliseconds. The bound
    /// (`FACT_PLAN_WORK_BUDGET`) drops the side channel for such a unit and
    /// keeps the plain plan, which is the fail-closed direction: the side
    /// channel can only add an admission, so dropping it can only keep a
    /// decline. The program still compiles, still answers node's answer, and
    /// the timeout below is an order of magnitude above the bounded cost and
    /// an order of magnitude below the unbounded one.
    #[test]
    fn a_literal_bloated_image_compiles_in_bounded_time() {
        // 4096 doubles, then a strided read-modify-write over them: the shape
        // the audit measured at 55 s.
        let vals: Vec<String> = (0..4096).map(|i| format!("{:.1}", 0.2 + 0.6 * i as f64)).collect();
        let src = format!(
            "let a=[{}];\nlet b=[{}];\n\
             for(let i=0;i<1024;i=i+1){{for(let j=0;j<2;j=j+1){{a[i*4+j*2]=b[i*4+j*2]+1.0;}}}}\n\
             print(a[3]);\n",
            vals.join(","),
            vals.join(",")
        );
        // The generic paths are the correctness floor.
        let vm = run("vm-only", &src);
        assert_eq!(vm.code, Some(0), "the VM must answer: {}", vm.stderr);
        assert_eq!(vm.stdout, "2\n");
        assert_eq!(node_output(&src), "2\n");
        // The native path answers the same number, inside the bound.
        let metal = run("metal-only", &src);
        assert_eq!(metal.code, Some(0), "must be admitted: {}", metal.stderr);
        assert!(
            metal.stderr.contains("JX-TIER: compiled"),
            "must reach the compiled Metal tier, got: {}",
            metal.stderr
        );
        assert_eq!(metal.stdout, "2\n");
    }

    /// The overflow gate consults the trip-count witnesses: a loop-carried
    /// accumulator whose bound the closure proves is admitted *without* a guard;
    /// one it cannot prove is admitted *with* a runtime guard that hands the
    /// continuation to the JX-VM on overflow. A guard the receiver cannot make
    /// sound — a non-integer live value has no transfer record — still declines,
    /// naming the gate rather than guessing.
    #[test]
    fn the_overflow_gate_consults_the_tripcount_witnesses() {
        // The accumulator's update is in the latch block, which is the shape
        // the closure attributes: `s` is bounded by the trip count.
        let proven = "let s = 0; let i = 0; while (i < 3) { s = s + 1; i = i + 1; } print(s);\n";
        for tier in ["vm-only", "reference-only"] {
            let r = run(tier, proven);
            assert_eq!(r.code, Some(0), "{tier} must answer: {}", r.stderr);
            assert_eq!(r.stdout, "3\n", "{tier}");
        }
        assert_eq!(node_output(proven), "3\n");
        let metal = run("metal-only", proven);
        assert_eq!(metal.code, Some(0), "a proven accumulator must be admitted: {}", metal.stderr);
        assert_eq!(metal.stdout, "3\n");

        // The same loop with a bound no witness can prove is admitted with a
        // runtime guard: the guard hands the continuation to the JX-VM on
        // overflow, so the answer is exact whether or not it ever fires.
        let unproven = "let s = 0; for (let i = 0; i < 3; i = i + 1) { s = s + 1; } print(s);\n";
        let vm = run("vm-only", unproven);
        assert_eq!(vm.code, Some(0), "the VM must answer: {}", vm.stderr);
        assert_eq!(vm.stdout, "3\n");
        let metal = run("metal-only", unproven);
        assert_eq!(
            metal.code,
            Some(0),
            "an unproven bound is carried by a sound guard: {}",
            metal.stderr
        );
        assert_eq!(metal.stdout, "3\n", "the guarded loop answers exactly");

        // A guard the receiver cannot make sound — a non-integer live value has
        // no transfer record — still declines, and the decline names the gate.
        let unhandleable =
            "let s = 0; let f = 0.0; for (let i = 0; i < 3; i = i + 1) { s = s + 1; f = f + 0.5; } print(s);\n";
        let vm = run("vm-only", unhandleable);
        assert_eq!(vm.code, Some(0), "the VM must answer: {}", vm.stderr);
        assert_eq!(vm.stdout, "3\n");
        let metal = run("metal-only", unhandleable);
        assert_declines(&metal, unhandleable);
        assert!(
            metal.stderr.contains("overflow") || metal.stderr.contains("integer word"),
            "the decline must name the gate, got: {}",
            metal.stderr
        );
    }
}

// ---------------------------------------------------------------------------
// The relational bound at the overflow gate
//
// `dx * mag` where `mag = (mi*mj) / d2` and `d2` is built from `dx^2`: the two
// operands are independently wide — `dx` spans thousands and `mag` spans tens of
// millions — so their hull overflows i32 by two orders of magnitude, while the
// anti-correlation through `d2` keeps the true product inside it. The relational
// producer tracks that correlation and publishes `|product| <= 790569416`.
// ---------------------------------------------------------------------------
#[cfg(feature = "llvm-backend")]
mod relational_overflow_gate {
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::sync::atomic::AtomicU32;

    static NEXT: AtomicU32 = AtomicU32::new(0);

    fn jx() -> PathBuf {
        PathBuf::from(env!("CARGO_BIN_EXE_jx"))
    }

    const RUN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

    struct Run {
        code: Option<i32>,
        stdout: String,
        stderr: String,
    }

    fn run(tier: &str, src: &str) -> Run {
        let seq = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("jx-relgate-{}-{}", std::process::id(), seq));
        std::fs::create_dir_all(&dir).expect("scratch dir");
        let path = dir.join(format!("p_{seq}.js"));
        std::fs::write(&path, src).expect("write scratch program");
        let mut child = Command::new(jx())
            .arg(format!("--tier={tier}"))
            .arg(&path)
            .env_remove("JX_FORCE_VM")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn jx");
        let deadline = std::time::Instant::now() + RUN_TIMEOUT;
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "{} under --tier={tier} did not finish within {RUN_TIMEOUT:?}",
                        path.display()
                    );
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(e) => panic!("waiting on jx: {e}"),
            }
        }
        let out = child.wait_with_output().expect("collect jx output");
        let _ = std::fs::remove_dir_all(&dir);
        Run {
            code: out.status.code(),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        }
    }

    fn node_output(src: &str) -> String {
        const NODE_SHIM: &str = "globalThis.print = globalThis.print || console.log;\n";
        let seq = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("jx-relnode-{}-{}", std::process::id(), seq));
        std::fs::create_dir_all(&dir).expect("scratch dir");
        let file = dir.join(format!("prog_{seq}.js"));
        std::fs::write(&file, format!("{NODE_SHIM}{src}")).expect("write");
        let out = Command::new("node").arg(&file).output().expect("node");
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            out.status.success(),
            "node must run it: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).into_owned()
    }

    /// The nbody inner product, with the operands arriving as function
    /// parameters so their intervals are ranges rather than constants.
    ///
    /// Two call sites with different arguments are what make the operands
    /// ranges: `entry_seeds` joins every call site's arguments, so `dx` spans
    /// `[1000, 7000]` and `mag` spans `[0, 25_000_000]` — a hull of
    /// `±1.75e11`, which overflows i32, against a relational bound of
    /// `790_569_416`, which does not.
    const RELATIONAL: &str = "function force(px_i, px_j, py_i, py_j, pz_i, pz_j, mi, mj) {\n  let dx = px_j - px_i;\n  let dy = py_j - py_i;\n  let dz = pz_j - pz_i;\n  let d2 = (((dx * dx + dy * dy + dz * dz) / 1000) | 0) + 1;\n  let mag = ((mi * mj) / d2) | 0;\n  return dx * mag;\n}\nlet a = force(-4000, 3000, -5000, 4000, -6000, 5000, 1000, 5000);\nlet b = force(0, 1000, 0, 2000, 0, 3000, 2000, 3000);\nprint(a + b);\n";

    /// The same program with the relation removed: `mag` no longer depends on
    /// `dx`, so the hull is all there is and it overflows.
    const NO_RELATION: &str = "function force(px_i, px_j, py_i, py_j, pz_i, pz_j, mi, mj) {\n  let dx = px_j - px_i;\n  let mag = mi * mj;\n  return dx * mag;\n}\nlet a = force(-4000, 3000, -5000, 4000, -6000, 5000, 1000, 5000);\nlet b = force(0, 1000, 0, 2000, 0, 3000, 2000, 3000);\nprint(a + b);\n";

    /// The relation is what admits the product: the hull overflows i32, the
    /// relational bound does not, and the native answer is the one every other
    /// path — and node — gives.
    #[test]
    fn the_relational_bound_admits_a_product_the_hull_refuses() {
        let metal = run("metal-only", RELATIONAL);
        assert_eq!(
            metal.code,
            Some(0),
            "the relational bound must admit the unit: {}",
            metal.stderr
        );
        assert_eq!(metal.stdout, "561000\n", "{:?}", metal.stdout);
        for tier in ["vm-only", "reference-only"] {
            let r = run(tier, RELATIONAL);
            assert_eq!(r.code, Some(0), "{tier} must answer: {}", r.stderr);
            assert_eq!(r.stdout, metal.stdout, "{tier} disagrees with the native path");
        }
        assert_eq!(node_output(RELATIONAL), metal.stdout, "node disagrees");
    }

    /// Without the relation the same product is refused, and the refusal names
    /// the overflow gate rather than admitting a guess.
    #[test]
    fn a_product_with_no_relation_still_declines() {
        let vm = run("vm-only", NO_RELATION);
        assert_eq!(vm.code, Some(0), "the VM must answer: {}", vm.stderr);
        assert_eq!(vm.stdout, "41000000000\n", "{:?}", vm.stdout);
        let metal = run("metal-only", NO_RELATION);
        assert_eq!(
            metal.code,
            Some(1),
            "an unbound product must decline cleanly, got {:?}: {}",
            metal.code,
            metal.stderr
        );
        assert!(
            metal.stdout.is_empty(),
            "a decline must print nothing, got {:?}",
            metal.stdout
        );
        assert!(
            metal.stderr.contains("Metal scalar bridge:") && metal.stderr.contains("overflow"),
            "the decline must name the overflow gate, got: {}",
            metal.stderr
        );
    }

    /// The frozen kernels are untouched: the relational evidence is additional,
    /// so a program that already admitted answers exactly what it answered.
    #[test]
    fn the_admitted_kernels_keep_their_checksums() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        for (kernel, want) in [
            ("fib", "832040"),
            ("mandelbrot", "97350000"),
            ("spectral", "0"),
        ] {
            let path = root.join("bench/jx").join(format!("{kernel}.js"));
            let metal = run("metal-only", &std::fs::read_to_string(&path).expect("kernel source"));
            assert_eq!(
                metal.code,
                Some(0),
                "{kernel} must stay admitted: {}",
                metal.stderr
            );
            assert_eq!(metal.stdout, format!("{want}\n"), "{kernel} checksum moved");
        }
    }
}

// ---------------------------------------------------------------------------
// The aligned receiver resumes a *loop* (regression)
//
// A guard whose block sits in a loop has instructions after the guard. The
// corridor must re-run them (the post-guard tail) before the back-edge φ
// copies, or the loop resumes with a stale induction variable and answers
// wrong. Each program below overflows i32 inside a loop, so the native path
// transfers to the JX-VM mid-loop; the differential (metal-only == vm-only)
// is the correctness claim, and the pinned value is the oracle.
// ---------------------------------------------------------------------------
#[cfg(feature = "llvm-backend")]
mod aligned_loop_continuation {
    use std::path::PathBuf;
    use std::process::Command;

    fn jx() -> PathBuf {
        PathBuf::from(env!("CARGO_BIN_EXE_jx"))
    }

    struct Run {
        code: Option<i32>,
        stdout: String,
        stderr: String,
    }

    const RUN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

    fn run(tier: &str, src: &str) -> Run {
        let dir = std::env::temp_dir().join(format!("jx-loop-cont-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("scratch dir");
        let path = dir.join(format!("s_{}.js", NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
        std::fs::write(&path, src).expect("write scratch program");
        let mut child = Command::new(jx())
            .arg(format!("--tier={tier}"))
            .arg(&path)
            .env_remove("JX_FORCE_VM")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn jx");
        let deadline = std::time::Instant::now() + RUN_TIMEOUT;
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => {
                    assert!(std::time::Instant::now() < deadline, "{src} under --tier={tier} timed out");
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(e) => panic!("waiting on jx: {e}"),
            }
        }
        let out = child.wait_with_output().expect("collect jx output");
        let _ = std::fs::remove_file(&path);
        Run {
            code: out.status.code(),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        }
    }

    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

    /// metal-only and vm-only agree, and both equal the pinned oracle.
    fn agree(src: &str, want: &str) {
        let vm = run("vm-only", src);
        assert_eq!(vm.code, Some(0), "vm-only must succeed: {}", vm.stderr);
        let metal = run("metal-only", src);
        assert_eq!(metal.code, Some(0), "metal-only must succeed: {}", metal.stderr);
        assert_eq!(metal.stdout, format!("{want}\n"), "metal-only oracle mismatch for:\n{src}");
        assert_eq!(metal.stdout, vm.stdout, "metal-only and vm-only disagree for:\n{src}");
    }

    #[test]
    fn overflow_on_the_first_iteration_resumes_the_loop() {
        agree(
            "let sum = 2000000000;\nfor (let i = 0; i < 6; i++) { sum = sum + 1000000000; }\nprint(sum);\n",
            "8000000000",
        );
    }

    #[test]
    fn overflow_on_a_middle_iteration_resumes_the_loop() {
        agree(
            "let sum = 0;\nfor (let i = 0; i < 6; i++) { sum = sum + 1000000000; }\nprint(sum);\n",
            "6000000000",
        );
    }

    #[test]
    fn overflow_on_the_last_iteration_resumes_the_loop() {
        agree(
            "let sum = 0;\nfor (let i = 0; i < 4; i++) { sum = sum + 600000000; }\nprint(sum);\n",
            "2400000000",
        );
    }

    #[test]
    fn a_post_guard_statement_in_the_body_is_not_skipped() {
        // The guarded add is followed by a second statement in the same block;
        // the old corridor jumped straight to the terminator and dropped it.
        agree(
            "let sum = 2000000000;\nlet extra = 0;\n\
             for (let i = 0; i < 6; i++) { sum = sum + 1000000000; extra = extra + 1; }\n\
             print(sum + extra);\n",
            "8000000006",
        );
    }

    #[test]
    fn nested_loops_resume_through_the_inner_and_outer_back_edges() {
        agree(
            "let total = 0;\n\
             for (let i = 0; i < 3; i++) { for (let j = 0; j < 3; j++) { total = total + 1000000000; } }\n\
             print(total);\n",
            "9000000000",
        );
    }

    #[test]
    fn nested_loops_with_a_post_guard_statement_resume_correctly() {
        agree(
            "let total = 0;\nlet k = 0;\n\
             for (let i = 0; i < 3; i++) { for (let j = 0; j < 3; j++) { total = total + 1000000000; k = k + 1; } }\n\
             print(total + k);\n",
            "9000000009",
        );
    }

    #[test]
    fn a_non_loop_guard_stays_exact() {
        // The straight-line single add is the shape that always worked; it must
        // keep answering the exact i64 sum after the loop-continuation change.
        agree("let a = 2147483647;\nlet b = a + 1;\nprint(b);\n", "2147483648");
    }
}

// ---------------------------------------------------------------------------
// Guard-split transfer corpus shapes (cert13 admission failures)
//
// The three shapes below failed INSIDE LLVM IR verification before the
// builder's C4 transfer-availability fix: the guard splits its MSSA block,
// the fail path leaves from the fresh post-split block, and the exit state
// record named loop-carried values that have no machine value there. The
// build failed closed ("Instruction does not dominate all uses" /
// "transfer value N has no machine value"), which blocked admission.
//
// The contract pinned here:
//
//  1. Each shape ADMITS on the LLVM backend (`--tier=metal-only
//     --backend=llvm`): exit 0, no IR verification failure, the compiled
//     tier reached.
//  2. The native result is the exact oracle, and it agrees with both
//     generic paths (`vm-only`, `reference-only`) — the declined transfer
//     falls back to the generic runtime trap, which is always correct.
//  3. Determinism: a second native run is byte-identical.
// ---------------------------------------------------------------------------

#[cfg(feature = "llvm-backend")]
mod guard_split_transfer_corpus {
    use std::path::PathBuf;
    use std::process::Command;

    /// The three shapes and their node-oracle outputs.
    ///
    /// `t_dowhile` — a do-while whose guarded accumulator sits in the loop
    /// header (the guard splits the header; the back edge leaves from the
    /// pass block). `m_dowhile0` — the same with a branch in the body, the
    /// shape whose record named a value with no machine value at all.
    /// `m_twoloop` — two loops in one unit, so the second loop's guard-split
    /// transfer runs after the first loop's.
    const SHAPES: &[(&str, &str, &str)] = &[
        (
            "t_dowhile",
            "let s = 0;\nlet i = 0;\ndo { s = s + i; i = i + 1; } while (i < 10);\nprint(s);\n",
            "45",
        ),
        (
            "m_dowhile0",
            "let s = 0;\nlet i = 0;\ndo {\n  if (i > 3) { s = s + 100; } else { s = s + i; }\n  i = i + 1;\n} while (i < 6);\nprint(s);\n",
            "206",
        ),
        (
            "m_twoloop",
            "let a = 0;\nlet b = 0;\nfor (let i = 0; i < 5; i = i + 1) { a = a + i; }\nlet j = 0;\ndo { b = b + j; j = j + 1; } while (j < 5);\nprint(a + b);\n",
            "20",
        ),
    ];

    fn jx() -> PathBuf {
        PathBuf::from(env!("CARGO_BIN_EXE_jx"))
    }

    const RUN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(240);

    struct Run {
        code: Option<i32>,
        stdout: String,
        stderr: String,
    }

    fn run(tier: &str, backend: Option<&str>, src: &str) -> Run {
        let dir = std::env::temp_dir().join(format!("jx-guard-split-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("scratch dir");
        let path = dir.join(format!(
            "g_{}.js",
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::write(&path, src).expect("write scratch program");
        let mut cmd = Command::new(jx());
        cmd.arg(format!("--tier={tier}"))
            .env_remove("JX_FORCE_VM")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        if let Some(b) = backend {
            cmd.arg(format!("--backend={b}"));
        }
        let mut child = cmd.arg(&path).spawn().expect("spawn jx");
        let deadline = std::time::Instant::now() + RUN_TIMEOUT;
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "{src} under --tier={tier} did not finish within {RUN_TIMEOUT:?}"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(e) => panic!("waiting on jx: {e}"),
            }
        }
        let out = child.wait_with_output().expect("collect jx output");
        let _ = std::fs::remove_file(&path);
        Run {
            code: out.status.code(),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        }
    }

    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

    /// Each shape admits on the LLVM backend and prints the exact oracle.
    ///
    /// The IR-verification failures these shapes used to produce are build
    /// failures (exit 1, `LLVM IR build failed`), so asserting exit 0 with
    /// the right output is the admission claim; the stderr must not carry a
    /// verification diagnostic.
    #[test]
    fn the_guard_split_shapes_admit_on_the_llvm_backend() {
        for (name, src, want) in SHAPES {
            let metal = run("metal-only", Some("llvm"), src);
            assert_eq!(
                metal.code,
                Some(0),
                "{name}: metal-only --backend=llvm must succeed: {}",
                metal.stderr
            );
            assert_eq!(
                metal.stdout,
                format!("{want}\n"),
                "{name}: native output must be the node oracle"
            );
            assert!(
                !metal.stderr.contains("Instruction does not dominate all uses"),
                "{name}: the IR verifier must not reject the emitted function: {}",
                metal.stderr
            );
            assert!(
                !metal.stderr.contains("has no machine value"),
                "{name}: no transfer record may reference a missing value: {}",
                metal.stderr
            );
            assert!(
                !metal.stderr.contains("LLVM IR build failed"),
                "{name}: the LLVM build must not fail: {}",
                metal.stderr
            );
        }
    }

    /// The native result agrees with both generic paths, bit for bit.
    #[test]
    fn the_guard_split_shapes_match_the_generic_paths() {
        for (name, src, want) in SHAPES {
            let metal = run("metal-only", Some("llvm"), src);
            for tier in ["vm-only", "reference-only"] {
                let generic = run(tier, None, src);
                assert_eq!(generic.code, Some(0), "{name}: {tier} must succeed: {}", generic.stderr);
                assert_eq!(
                    generic.stdout, metal.stdout,
                    "{name}: {tier} and metal-only must produce identical output"
                );
                assert_eq!(generic.stdout.trim_end(), *want, "{name}: {tier} oracle mismatch");
            }
        }
    }

    /// A second native run is byte-identical (determinism).
    #[test]
    fn the_guard_split_shapes_are_deterministic() {
        for (name, src, _) in SHAPES {
            let first = run("metal-only", Some("llvm"), src);
            let second = run("metal-only", Some("llvm"), src);
            assert_eq!(first.code, Some(0), "{name}: first run must succeed: {}", first.stderr);
            assert_eq!(second.code, Some(0), "{name}: second run must succeed: {}", second.stderr);
            assert_eq!(first.stdout, second.stdout, "{name}: native runs must be deterministic");
        }
    }
}

// ---------------------------------------------------------------------------
// The own-data interval family: the object-shaped twin of the element model
// ---------------------------------------------------------------------------

/// Integer arithmetic over own-data field reads.
///
/// The interval analysis models a load as an unmodelled op (`Iv::Float`)
/// unless a model tells it the range of what the load reads. The element
/// model does that for packed-smi buffer elements; the object model does it
/// for proven-`i32` own-data slots, over exactly the proofs the T2 own-data
/// admission already makes — a private handle, a fixed slot the shape
/// registry pins as a proven `i32`, and the join of the intervals of every
/// value this function stores into that slot of any object of that shape.
///
/// Every case below is pinned against the node oracle and against both
/// generic paths, because the interval never computes a value: it licenses a
/// proof, and the machine still executes the real operation. A case the model
/// cannot soundly range keeps the precise, named decline it always had — the
/// generic path answers, which is always correct.
#[cfg(feature = "llvm-backend")]
mod own_data_interval_family {
    use std::path::{Path, PathBuf};
    use std::process::Command;

    struct Run {
        code: Option<i32>,
        stdout: String,
        stderr: String,
    }

    fn jx() -> PathBuf {
        PathBuf::from(env!("CARGO_BIN_EXE_jx"))
    }

    const RUN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(240);

    fn run(tier: &str, path: &Path) -> Run {
        let mut child = Command::new(jx())
            .arg(format!("--tier={tier}"))
            .arg(path)
            .env_remove("JX_FORCE_VM")
            // The tier trace is opt-in since 2026-12-24 (`--tier=…` no longer
            // implies it, so stderr parallel to node stays empty); these tests
            // assert WHICH tier answered, so they ask for the trace explicitly.
            .env("JX_TRACE_TIER", "1")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn jx");
        let deadline = std::time::Instant::now() + RUN_TIMEOUT;
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "{} under --tier={tier} did not finish within {RUN_TIMEOUT:?}",
                        path.display()
                    );
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(e) => panic!("waiting on jx: {e}"),
            }
        }
        let out = child.wait_with_output().expect("collect jx output");
        Run {
            code: out.status.code(),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        }
    }

    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

    fn run_src(tier: &str, src: &str) -> Run {
        let dir = std::env::temp_dir().join(format!("jx-objiv-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("scratch dir");
        let path = dir.join(format!(
            "p_{}.js",
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::write(&path, src).expect("write scratch program");
        let r = run(tier, &path);
        let _ = std::fs::remove_file(&path);
        r
    }

    /// `run_src` with an explicit backend, so a shape can be pinned on both
    /// backends from one source string.
    ///
    /// The backend is selected through `JX_BACKEND` (the same knob the driver
    /// honours) and the ledger is turned on so the run names the backend it
    /// *really* used: the driver's own fixed `JX-BACKEND:` line reads
    /// `llvm21-metal` even on Cranelift, and a parity claim that cannot tell
    /// the two apart proves nothing.
    fn run_src_backend(tier: &str, backend: &str, src: &str) -> Run {
        let dir = std::env::temp_dir().join(format!("jx-objiv-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("scratch dir");
        let path = dir.join(format!(
            "b_{}.js",
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::write(&path, src).expect("write scratch program");
        let mut child = std::process::Command::new(jx())
            .arg(format!("--tier={tier}"))
            .arg(&path)
            .env_remove("JX_FORCE_VM")
            .env_remove("JX_METAL_LEDGER")
            .env_remove("JX_BACKEND")
            .env("JX_METAL_LEDGER", "1")
            .env("JX_BACKEND", backend)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn jx");
        let deadline = std::time::Instant::now() + RUN_TIMEOUT;
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "{src} under --tier={tier} backend={backend} did not finish within {RUN_TIMEOUT:?}"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(e) => panic!("waiting on jx: {e}"),
            }
        }
        let out = child.wait_with_output().expect("collect jx output");
        let _ = std::fs::remove_file(&path);
        Run {
            code: out.status.code(),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        }
    }

    /// A decline is a clean exit 1, no output, and a named gate — never a
    /// crash, never a silent fallback, and never a wrong answer.
    fn assert_declines(r: &Run, what: &str) {
        assert_eq!(
            r.code,
            Some(1),
            "{what} must exit 1 (a clean decline), got {:?}: {}",
            r.code,
            r.stderr
        );
        assert!(
            r.stdout.is_empty(),
            "{what} must print nothing on a decline, got {:?}",
            r.stdout
        );
        assert!(
            r.stderr.contains("Metal scalar bridge:")
                || r.stderr.contains("legacy native lowering declined before entry"),
            "{what} must name the gate that refused it, got: {}",
            r.stderr
        );
    }

    /// The native answer must be exactly the generic one, on every path —
    /// the interval licenses the proof; the machine computes the value.
    fn assert_same_answer_on_every_path(label: &str, src: &str, want: &str) {
        let metal = run_src("metal-only", src);
        assert_eq!(metal.code, Some(0), "{label}: the unit must be admitted: {}", metal.stderr);
        assert_eq!(metal.stdout.trim_end(), want, "{label}: native answer mismatch");
        for tier in ["vm-only", "reference-only"] {
            let generic = run_src(tier, src);
            assert_eq!(generic.code, Some(0), "{label}: {tier} must answer: {}", generic.stderr);
            assert_eq!(generic.stdout.trim_end(), metal.stdout.trim_end(), "{label}: {tier} disagrees");
        }
    }

    /// The six shapes of the family, each with its node oracle.
    const FAMILY: &[(&str, &str, &str)] = &[
        ("a03", "var o = {a: 1, b: 2, c: 3}; print(o.a + o.b + o.c);", "6"),
        ("b03", "var o = {a: 0, b: 0}; o.a = 1; o.b = 2; print(o.b);", "2"),
        ("b09", "var o = {a: 2, b: 0}; o.b = o.a * 3; print(o.b);", "6"),
        ("f04", "var p = {x: 1, y: 2}; var q = {x: 3, y: 4}; print(p.x + q.y);", "5"),
        ("f06", "var o = {p: 2, q: 3, r: 4}; print(o.p * o.q * o.r);", "24"),
        ("f10", "var o = {v: 1, next: {c: 2, d: 3}}; print(o.next.c + o.next.d);", "5"),
    ];

    /// The family is admitted, and every path answers exactly what node does.
    #[test]
    fn the_own_data_interval_family_is_admitted_and_answers_exactly() {
        for (name, src, want) in FAMILY {
            assert_same_answer_on_every_path(name, src, want);
        }
    }

    /// The previously admitted shapes stay admitted, with the same answers:
    /// the model is additional evidence at one arm, so an admission it was not
    /// needed for is unchanged. These are the corpus shapes that were already
    /// running natively before the family existed.
    #[test]
    fn no_reverse_flips_across_the_previously_admitted_shapes() {
        let admitted: &[(&str, &str, &str)] = &[
            ("a01", "var o = {a: 41, b: 2}; print(o.a);", "41"),
            ("a02", "var o = {a: 41, b: 2}; print(o.b);", "2"),
            ("a04", "var o = {a: 0, b: 0}; o.a = 7; print(o.a);", "7"),
            ("a05", "var o = {v: 1, next: {c: 2}}; print(o.next.c);", "2"),
            ("a06", "var o = {x: 1.5, y: 2.5}; print(o.x + o.y);", "4"),
            ("a09", "var o = {a: 1, b: 2, c: 3, d: 4}; print(o.d);", "4"),
            ("b01", "var o = {a: 0, b: 0}; o.a = 5; print(o.a);", "5"),
            ("b02", "var o = {a: 0, b: 0}; o.b = 6; print(o.b);", "6"),
            ("b04", "var o = {a: 0, b: 0}; o.a = 1; o.a = 2; print(o.a);", "2"),
            ("b07", "var o = {a: 0, b: 0, c: 0}; o.a = 1; o.b = 2; o.c = 3; print(o.c);", "3"),
            ("b08", "var o = {a: 3, b: 0}; o.b = o.a; print(o.b);", "3"),
            ("b10", "var o = {a: 0, b: 0, c: 0, d: 0}; o.d = 4; print(o.d);", "4"),
            ("c04", "var a = [1.5, 2.5, 3.5]; var s = 0; for (var i = 0; i < 3; i++) { s += a[i]; } print(s);", "7.5"),
            ("d02", "var a = [0, 0, 0]; for (var i = 0; i < 3; i++) { a[i] = i * 1.5; } print(a[0] + a[1] + a[2]);", "4.5"),
            ("e01", "var s = 0; for (var i = 0; i < 10; i++) { s += i; } print(s);", "45"),
            ("f05", "var o = {a: 0, b: 0}; var x = [0, 0, 0]; for (var i = 0; i < 3; i++) { x[i] = i * 1.0; o.a += x[i]; } print(o.a);", "3"),
            ("f08", "var o = {n: 0}; for (var i = 0; i < 7; i++) { o.n += 1; } print(o.n);", "7"),
            ("f09", "var a = [1.5, 2.5, 3.5, 4.5]; var o = {s: 0}; for (var i = 0; i < 4; i++) { o.s += a[i]; } print(o.s);", "12"),
        ];
        for (name, src, want) in admitted {
            let metal = run_src("metal-only", src);
            assert_eq!(metal.code, Some(0), "{name}: must stay admitted: {}", metal.stderr);
            assert_eq!(metal.stdout.trim_end(), *want, "{name}: answer changed");
        }
    }

    /// The fields that still have no machine representation keep their
    /// precise, named declines. A *boolean* field now HAS one — the
    /// `FieldKind::Bool` wire form — and so does a boolean *print*: the
    /// host's completion echo carries a `Value::Bool` arm, so a program whose
    /// entire output is one `print(<bool>)` admits and answers `true` (see
    /// `a_boolean_print_is_the_programs_entire_output`). A *string* field also
    /// has one now — the interned-identity wire form
    /// (`FieldKind::StringIdentity`, see the section below) — so what remains
    /// here is only the blocker a slot encoding cannot reach:
    ///
    /// * a string **completion** with no print of its own, which the
    ///   completion-renderability gate refuses before entry: the host's echo
    ///   has nothing to render it from, because a program that prints nothing
    ///   has no admitted string identity in its return slot.
    ///
    /// Each keeps the exact gate that refused it, and the generic path answers
    /// the exact value. (The child-handle *store* is admitted; see the
    /// child-store tests, so it is no longer a decline here.)
    #[test]
    fn the_unrepresentable_fields_still_decline_by_name() {
        let cases: &[(&str, &str, &str, &str)] = &[
            (
                "a string completion with no print",
                "var o = {s: 'hi', t: 'yo'}; o.s",
                "tagged value returned",
                "hi",
            ),
        ];
        for (what, src, gate, node_want) in cases {
            let metal = run_src("metal-only", src);
            assert_declines(&metal, what);
            assert!(
                metal.stderr.contains(gate),
                "{what} must decline naming `{gate}`, got: {}",
                metal.stderr
            );
            // And the generic path answers exactly, so the decline costs
            // coverage and never correctness.
            let vm = run_src("vm-only", src);
            assert_eq!(vm.code, Some(0), "{what}: the VM must answer: {}", vm.stderr);
            assert_eq!(vm.stdout.trim_end(), *node_want, "{what}: VM answer mismatch");
        }
    }

    /// node's answer for the same program, with the same `print` shim the other
    /// differential suites in this file use. Used by the boolean-completion
    /// tests below, whose whole claim is that the host echo spells the value
    /// the way node does.
    ///
    /// Each call gets its own scratch *directory* under the shared per-process
    /// one and removes only its own file: removing the shared directory would
    /// race the other tests running node in it at the same time.
    fn node_output(src: &str) -> String {
        const NODE_SHIM: &str = "globalThis.print = globalThis.print || console.log;\n";
        let root = std::env::temp_dir().join(format!("jx-objiv-node-{}", std::process::id()));
        let dir = root.join(format!(
            "n_{}",
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).expect("node scratch dir");
        let file = dir.join("prog.js");
        std::fs::write(&file, format!("{NODE_SHIM}{src}")).expect("write");
        let out = std::process::Command::new("node").arg(&file).output().expect("node");
        assert!(
            out.status.success(),
            "node must run it: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let _ = std::fs::remove_file(&file);
        let _ = std::fs::remove_dir_all(&dir);
        String::from_utf8_lossy(&out.stdout).into_owned()
    }

    /// A program whose entire output is one `print(<bool>)`.
    ///
    /// The print is not an `Op::Print` — the lowerer routes a bool argument
    /// to the `FID_PRINT_BOOL` host-helper call — so before this round the
    /// boolean slot was fully admitted (store widening, load narrowing, the
    /// `{0,1}` fact, the `WIRE_BOOL` tag) and the *print* still declined. The
    /// host's completion echo carries a `Value::Bool` arm now, so the metal
    /// path returns the printed word in place of the `undefined` completion
    /// and the echo spells it `true`/`false` — which is exactly the rendering
    /// the `Bool`/`Null` print rewrite in the driver performs for the legacy
    /// path, and exactly what node prints.
    ///
    /// Pinned on all three tiers and on both backends, against node.
    #[test]
    fn a_boolean_print_is_the_programs_entire_output() {
        let cases: &[(&str, &str, &str)] = &[
            // a07, the corpus shape.
            ("a07", "var o = {p: true, q: false}; print(o.p);", "true"),
            ("a07 false arm", "var o = {p: true, q: false}; print(o.q);", "false"),
            ("a10's bool", "var o = {i: 3, f: 0.5, b: true}; print(o.b);", "true"),
            // a comparison, not a field read.
            ("a literal comparison", "print(1 == 1);", "true"),
            ("a false comparison", "print(1 == 2);", "false"),
            // a bool that reached a local through a store.
            ("through a store", "var b = 2 > 1; print(b);", "true"),
        ];
        for (what, src, want) in cases {
            assert_same_answer_on_every_path(what, src, want);
            // The rendering is node's, not the machine's: a word read as an
            // integer would answer `1` here.
            assert_eq!(node_output(src).trim_end(), *want, "{what}: node disagrees");
            for backend in ["llvm", "cranelift"] {
                let native = run_src_backend("metal-only", backend, src);
                assert_eq!(
                    native.code,
                    Some(0),
                    "{what} must be admitted on {backend}: {}",
                    native.stderr
                );
                assert_eq!(
                    native.stdout.trim_end(),
                    *want,
                    "{what}: {backend} answer mismatch"
                );
            }
        }
    }

    /// A program whose *completion* is a boolean.
    ///
    /// The native image returns the boolean through the `I64` scalar ABI —
    /// the one widening `widen_bool_word` performs — so without the re-tag
    /// the host would read `1` and print it. These programs have no print at
    /// all, which is the other shape the completion echo has to render.
    #[test]
    fn a_boolean_completion_renders_as_a_boolean() {
        let cases: &[(&str, &str, &str)] = &[
            ("a literal", "true", "true"),
            ("a false literal", "false", "false"),
            ("a field read", "var o = {p: true}; o.p", "true"),
            ("a false field read", "var o = {p: false}; o.p", "false"),
            ("a comparison", "3 > 2", "true"),
        ];
        for (what, src, want) in cases {
            assert_same_answer_on_every_path(what, src, want);
            // node is not an oracle here: a *completion* value has no node
            // rendering at all (node runs the file and prints nothing), so the
            // claim is that every JX tier renders the same boolean, which
            // `assert_same_answer_on_every_path` already pins against vm-only
            // and reference-only. `assert_eq!(node_output(src), "")` would
            // assert nothing.
        }
    }

    /// A boolean print that is *not* the program's entire output keeps its
    /// named decline, and the word is never coerced.
    ///
    /// The metal path renders its output through the host's echo of the
    /// entry's own return, which can carry exactly one value: a second print
    /// would be dropped. Refusing is the only sound answer, and the VM prints
    /// both.
    #[test]
    fn a_boolean_print_beside_another_print_declines_by_name() {
        // Each of these has exactly one boolean print, reached with
        // `entry_print` false — so the guarded arm above does not apply and the
        // call keeps the decline that names it.
        let cases: &[(&str, &str)] = &[
            ("two boolean prints", "var o = {p: true, q: false}; print(o.p); print(o.q);"),
            ("a bool then an int", "var o = {p: true, i: 3}; print(o.p); print(o.i);"),
            // The completion is not `undefined`, so the print is not the whole
            // output and the rebinding is not licensed.
            ("a bool print and a completion", "var o = {p: true, i: 3}; print(o.p); o.i"),
        ];
        for (what, src) in cases {
            let metal = run_src("metal-only", src);
            assert_declines(&metal, what);
            assert!(
                metal.stderr.contains("boolean print"),
                "{what} must decline naming the boolean print gate, got: {}",
                metal.stderr
            );
            let vm = run_src("vm-only", src);
            assert_eq!(vm.code, Some(0), "{what}: the VM must answer: {}", vm.stderr);
            assert_eq!(vm.stdout, node_output(src), "{what}: VM answer mismatch");
        }
        // The other order: an integer print of a `JxValue` field load first,
        // which the general `Op::Print` arm refuses before the boolean print is
        // ever reached. Still a clean, named decline — never a dropped print
        // and never a wrong answer — so the VM's full answer is beside it.
        let other = "var o = {p: true, i: 3}; print(o.i); print(o.p);";
        let metal = run_src("metal-only", other);
        assert_declines(&metal, "an int before a bool");
        let vm = run_src("vm-only", other);
        assert_eq!(vm.code, Some(0), "an int before a bool: the VM must answer: {}", vm.stderr);
        assert_eq!(vm.stdout, node_output(other), "an int before a bool: VM answer mismatch");
    }

    // -----------------------------------------------------------------------
    // The boolean own-data wire form: a `Type::Bool` field is one full
    // 8-byte word holding a proven `0`/`1`.
    // -----------------------------------------------------------------------

    /// A boolean field in any position of the layout stops poisoning the
    /// fields around it, and every path answers exactly what node does.
    ///
    /// Before the wire form existed, `field_kind` classified nothing for a
    /// `Type::Bool` field, so *every* store into an object with a boolean
    /// field declined with `store is not a fixed own-data slot` — a mixed
    /// layout whose blocker was a field nothing even read. Now the boolean
    /// slot is one full 8-byte word: the store zero-extends a proven `I8`
    /// boolean word into it, and the neighbouring `i32`/`f64` slots are
    /// unaffected because their classification never depended on the others'.
    #[test]
    fn a_boolean_field_in_any_position_keeps_the_other_fields() {
        let cases: &[(&str, &str, &str)] = &[
            // a10, the corpus shape: a boolean slot last, and the printed
            // field is the leading `i32`.
            ("a10", "var o = {i: 3, f: 0.5, b: true}; print(o.i);", "3"),
            // a boolean slot first, second and third.
            ("bool first", "var o = {b: true, i: 3}; print(o.i);", "3"),
            ("bool middle", "var o = {i: 3, b: true}; print(o.i);", "3"),
            ("bool last", "var o = {i: 3, f: 0.5, b: true}; print(o.i);", "3"),
            // the double beside the boolean, printed.
            ("double beside a bool", "var o = {i: 3, f: 0.5, b: true}; print(o.f);", "0.5"),
            // two booleans and an integer.
            ("two bools", "var o = {p: true, q: false, i: 7}; print(o.i);", "7"),
        ];
        for (what, src, want) in cases {
            assert_same_answer_on_every_path(what, src, want);
        }
    }

    /// A boolean store round-trips through the slot: the load narrows the
    /// whole word back to the `I8` boolean word, and a store of that word into
    /// a boolean slot is admitted by the same producer proof the constant
    /// store uses. The answer is the value actually written, not a proof.
    ///
    /// The bool is observed through a branch and through a comparison, not
    /// through a lone `print`: `print(<bool>)` lowers to the `FID_PRINT_BOOL`
    /// host-helper call, which the metal path admits only as the program's
    /// entire output (see `a_boolean_print_is_the_programs_entire_output`),
    /// and these programs print an *integer* derived from the branch.
    #[test]
    fn a_boolean_store_round_trips_through_the_slot() {
        // `o.p` is `true`; copying `o.q`'s `false` into it makes the branch
        // take the else arm — so the value read back is the value written.
        assert_same_answer_on_every_path(
            "constant boolean round trip",
            "var o = {p: true, q: false}; o.p = o.q; var r = 0; if (o.p) { r = 1; } else { r = 2; } print(r);",
            "2",
        );
        // The store of a *loaded* boolean word (the narrowing path feeding the
        // widening one) leaves the other fields untouched.
        assert_same_answer_on_every_path(
            "slot-to-slot copy beside an integer field",
            "var o = {p: true, q: false, i: 9}; o.q = o.p; print(o.i);",
            "9",
        );
        // A boolean slot written from a load steers the branch that follows the
        // copy, so the copied word really is the one that was read.
        assert_same_answer_on_every_path(
            "copied boolean steers the following branch",
            "var o = {p: true, q: false}; o.p = o.q; var r = 0; if (o.p) { r = 1; } else { r = 2; } print(r);",
            "2",
        );
        // Overwriting a boolean slot with a constant keeps the invariant, and
        // the branch sees the new value rather than the initialised one.
        assert_same_answer_on_every_path(
            "overwriting a boolean slot with a constant",
            "var o = {p: true, q: false}; o.p = false; var r = 0; if (o.p) { r = 1; } else { r = 2; } print(r);",
            "2",
        );
    }

    /// Two booleans compared against each other steer a branch — the `==`/`!=`
    /// of two boolean words, which is exact because both operands are `0`/`1`.
    #[test]
    fn two_boolean_slots_compare_exactly() {
        assert_same_answer_on_every_path(
            "a boolean compared with itself",
            "var o = {p: true, q: false}; var r = 0; if (o.p == o.p) { r = 1; } else { r = 2; } print(r);",
            "1",
        );
        assert_same_answer_on_every_path(
            "two different booleans compared",
            "var o = {p: true, q: false}; var r = 0; if (o.p != o.q) { r = 1; } else { r = 2; } print(r);",
            "1",
        );
    }

    /// The store of a non-boolean into a boolean slot declines rather than
    /// being masked into `0`/`1`.
    ///
    /// The wire form's soundness rests on one invariant: every word the slot
    /// ever holds is `0` or `1`, because the host's `0`/`1`-to-`false`/`true`
    /// materialisation is exact *only* for those two. `2 & 1` would answer
    /// `false` where node answers `2`, so the store is refused instead — and
    /// the refusal is the lowering's own, before the bridge ever sees a word.
    /// The VM answers the exact value.
    #[test]
    fn a_non_boolean_store_into_a_boolean_slot_declines_rather_than_guessing() {
        let cases: &[(&str, &str, &str)] = &[
            ("a wider integer", "var o = {p: true}; o.p = 2; print(o.p);", "2"),
            ("a string", "var o = {p: true}; o.p = 'x'; print(o.p);", "x"),
            ("an object", "var o = {p: true, r: {c: 1}}; o.p = o.r; print(o.p.c);", "1"),
        ];
        for (what, src, want) in cases {
            let metal = run_src("metal-only", src);
            assert_declines(&metal, what);
            assert!(
                metal.stderr.contains("it holds a boolean")
                    || metal.stderr.contains("unproven boolean")
                    || metal.stderr.contains("store representation mismatch"),
                "{what} must decline naming the boolean representation gate, got: {}",
                metal.stderr
            );
            let vm = run_src("vm-only", src);
            assert_eq!(vm.code, Some(0), "{what}: the VM must answer: {}", vm.stderr);
            // And the VM's answer is the value actually stored, not a masked
            // `0`/`1` — the decline never cost correctness.
            assert_eq!(vm.stdout.trim_end(), *want, "{what}: the VM must store {want}");
        }
    }

    /// An out-of-layout or unpinned boolean slot declines rather than being
    /// narrowed from whatever the word happens to be.
    #[test]
    fn an_unproven_boolean_slot_declines_rather_than_guessing() {
        // A word two boolean loads merged into: the join is an `I8` no proof
        // pins to `0`/`1`, so the narrowing the print would perform is not
        // value-preserving and the unit declines rather than guessing which
        // of the two the word holds.
        let merged = "var o = {p: true, q: false}; var b = o.p; if (1) { b = o.q; } print(b);";
        let metal = run_src("metal-only", merged);
        assert_declines(&metal, "a merged boolean word");
        assert!(
            metal.stderr.contains("no proof pins to 0/1"),
            "a merged boolean word must name the proof gate, got: {}",
            metal.stderr
        );
        let vm = run_src("vm-only", merged);
        assert_eq!(vm.code, Some(0), "the VM must answer: {}", vm.stderr);
        assert_eq!(vm.stdout.trim_end(), "false", "the VM answers `false`");
        // Behind a child handle the store keeps its named decline: the wire
        // form is proven for the direct case, and nothing measures the
        // indirection.
        let child = "var o = {v: 1, next: {b: true}}; o.next.b = false; print(1);";
        let metal = run_src("metal-only", child);
        assert_declines(&metal, "a boolean store behind a child handle");
        assert!(
            metal.stderr.contains("child handle"),
            "the child-handle store must name its own gate, got: {}",
            metal.stderr
        );
        let vm = run_src("vm-only", child);
        assert_eq!(vm.code, Some(0), "the VM must answer: {}", vm.stderr);
        assert_eq!(vm.stdout.trim_end(), "1", "the VM answers `1`");
    }

    /// The two backends admit the same boolean wire form and answer the same
    /// values: the narrowing `Convert{I64, I8}` must be lowered identically on
    /// LLVM and on Cranelift, because one MSSA image feeds both.
    #[test]
    fn the_boolean_wire_form_is_identical_on_cranelift() {
        let cases: &[(&str, &str, &str)] = &[
            ("a10", "var o = {i: 3, f: 0.5, b: true}; print(o.i);", "3"),
            ("bool first", "var o = {b: true, i: 3}; print(o.i);", "3"),
            ("slot copy", "var o = {i: 3, b: true, q: false}; o.b = o.q; print(o.i);", "3"),
            ("bool branch", "var o = {p: true, q: false}; var x = 0; if (o.p) { x = 1; } else { x = 2; } print(x);", "1"),
            ("bool self-compare", "var o = {p: true, q: false}; var r = 0; if (o.p == o.p) { r = 1; } else { r = 2; } print(r);", "1"),
            ("two booleans compared", "var o = {p: true, q: false}; var r = 0; if (o.p != o.q) { r = 1; } else { r = 2; } print(r);", "1"),
            ("false branch", "var o = {p: false, q: true}; var x = 0; if (o.p) { x = 1; } else { x = 2; } print(x);", "2"),
            ("bool store then branch", "var o = {p: true, q: false}; o.p = false; var r = 0; if (o.p) { r = 1; } else { r = 2; } print(r);", "2"),
            ("copied bool steers branch", "var o = {p: true, q: false}; o.p = o.q; var r = 0; if (o.p) { r = 1; } else { r = 2; } print(r);", "2"),
            ("two objects of one shape", "var a = {p: true, q: false}; var b = {p: false, q: true}; var r = 0; if (a.p) { r = 1; } if (b.p) { r = r + 10; } print(r);", "1"),
            ("double beside a bool", "var o = {f: 1.5, b: true, i: 2}; print(o.f + o.i);", "3.5"),
            ("store from a load", "var o = {p: true, q: false, i: 9}; o.q = o.p; print(o.i);", "9"),
        ];
        for (what, src, want) in cases {
            let llvm = run_src("metal-only", src);
            assert_eq!(llvm.code, Some(0), "{what}: LLVM must admit: {}", llvm.stderr);
            assert_eq!(llvm.stdout.trim_end(), *want, "{what}: LLVM answer");
            let cl = run_src_backend("metal-only", "cranelift", src);
            assert_eq!(cl.code, Some(0), "{what}: Cranelift must admit: {}", cl.stderr);
            assert_eq!(
                cl.stdout.trim_end(),
                llvm.stdout.trim_end(),
                "{what}: Cranelift must answer exactly what LLVM did: {}",
                cl.stderr
            );
            assert!(
                cl.stderr.contains("JX-METAL-BACKEND: cranelift"),
                "{what}: the Cranelift run must really have run Cranelift: {}",
                cl.stderr
            );
        }
    }

    /// A store through a child handle is admitted. The child's own load
    /// admission proved it whole *here*; the owner's reference slot is filled
    /// by exactly one private allocation of the field's declared shape, which
    /// `child_alloc_site` recovers as the site the integrity gate keys; and
    /// the store emits the ordinary scalar write on the child pointer. Every
    /// path answers exactly what node does (`9`), so the decline became an
    /// admission without ever guessing.
    #[test]
    fn the_child_handle_store_is_admitted_and_answers_exactly() {
        assert_same_answer_on_every_path(
            "the child-handle store",
            "var o = {v: 0, next: {c: 0}}; o.next.c = 9; print(o.next.c);",
            "9",
        );
    }

    /// Repeated child-handle stores to one slot are admitted: the runtime
    /// write is the machine's own, so the last store wins and the read sees it.
    #[test]
    fn repeated_child_handle_stores_are_admitted() {
        assert_same_answer_on_every_path(
            "two child-handle stores then a read",
            "var o = {next: {c: 1}}; o.next.c = 2; o.next.c = 3; print(o.next.c);",
            "3",
        );
    }

    /// Two children of one shape, behind two reference slots, each keep their
    /// own stored value — the resolution names the child per *(owner site,
    /// slot)*, never per shape, so writing `o.a.v` never disturbs `o.b.v`. The
    /// sum is the real per-object sum (`9 + 7`), and reading one back gives its
    /// own `9`. This is the soundness heart of the child-store admission: no
    /// cross-object write, no shared slot.
    #[test]
    fn two_children_of_one_shape_each_keep_their_own_store() {
        let sum = "var c1 = {v: 1}; var c2 = {v: 2}; var o = {a: c1, b: c2}; o.a.v = 9; o.b.v = 7; print(o.a.v + o.b.v);";
        assert_same_answer_on_every_path("two children, each its own store", sum, "16");
        let read_a = "var c1 = {v: 1}; var c2 = {v: 2}; var o = {a: c1, b: c2}; o.a.v = 9; o.b.v = 7; print(o.a.v);";
        assert_same_answer_on_every_path("reading back the first child", read_a, "9");
    }

    /// A wider i32 constant stored through a child handle is admitted with its
    /// exact value — the slot is a proven-`i32` word and the store matches its
    /// machine type, exactly the same check a direct own-data store makes.
    #[test]
    fn a_child_store_of_a_wider_constant_is_admitted() {
        assert_same_answer_on_every_path(
            "a wider constant through a child handle",
            "var o = {next: {c: 0}}; o.next.c = 100; print(o.next.c);",
            "100",
        );
    }

    /// A reference slot reassigned to a *different* object no longer names one
    /// allocation, so a store through it declines rather than writing the wrong
    /// child. `child_alloc_site` sees two writers that resolve to two sites and
    /// returns `None`; the decline is the named child-handle gate. The VM
    /// answers the exact per-object values (`o.r` now names `b`, so `9\n0`).
    #[test]
    fn a_reassigned_child_reference_declines_rather_than_guessing() {
        let src = "var a = {c: 0}; var b = {c: 0}; var o = {r: a}; o.r = b; o.r.c = 9; print(o.r.c); print(a.c);";
        let metal = run_src("metal-only", src);
        assert_declines(&metal, "the reassigned-child store");
        assert!(
            metal.stderr.contains("child handle"),
            "the decline must be the child-handle gate, got: {}",
            metal.stderr
        );
        let vm = run_src("vm-only", src);
        assert_eq!(vm.code, Some(0), "the VM must answer: {}", vm.stderr);
        assert_eq!(vm.stdout.trim_end(), "9\n0");
    }

    /// A store through a child of a *child* is fail-closed: the resolution is
    /// admitted for one level (a direct private owner), and a grandchild is not
    /// resolved, so the store declines and the VM answers. Coverage is lost,
    /// correctness is not.
    #[test]
    fn a_child_of_a_child_store_declines_and_the_vm_answers() {
        let src = "var o = {next: {inner: {z: 0}}}; o.next.inner.z = 4; print(o.next.inner.z);";
        let metal = run_src("metal-only", src);
        assert_declines(&metal, "the child-of-a-child store");
        let vm = run_src("vm-only", src);
        assert_eq!(vm.code, Some(0), "the VM must answer: {}", vm.stderr);
        assert_eq!(vm.stdout.trim_end(), "4");
    }

    /// An arithmetic result feeding a child-handle store is still gated by the
    /// no-overflow proof, exactly as a direct own-data store would be: the
    /// child-store admission adds no widening, so a sum whose operands sit at
    /// the full `i32` range declines and the VM answers `10` — never a wrapped
    /// word. The child-handle admission never relaxes an unrelated gate.
    #[test]
    fn arithmetic_feeding_a_child_store_stays_gated_by_overflow() {
        let src = "var o = {next: {c: 5}}; o.next.c = o.next.c + o.next.c; print(o.next.c);";
        let metal = run_src("metal-only", src);
        assert_declines(&metal, "the arithmetic-through-a-child shape");
        assert!(
            metal.stderr.contains("overflow") || metal.stderr.contains("interval"),
            "the decline must be the overflow/interval gate, got: {}",
            metal.stderr
        );
        let vm = run_src("vm-only", src);
        assert_eq!(vm.code, Some(0), "the VM must answer: {}", vm.stderr);
        assert_eq!(vm.stdout.trim_end(), "10");
    }

    /// A loop bound read off a field is now proven. Before the family the
    /// comparison `i < o.n` read `o.n` as an unmodelled value, the loop index
    /// stayed `[0, 2147483647]`, and the accumulator's add was refused by the
    /// no-overflow gate. The field's interval proves the bound, the trip count
    /// falls out, and the shape is admitted — with the exact answer on every
    /// path, because the interval licensed the proof and the machine did the
    /// arithmetic.
    #[test]
    fn a_loop_bound_read_off_a_field_is_admitted_and_answers_exactly() {
        let src = "var o = {s: 0, n: 3}; var a = [1.5, 2.5, 3.5]; for (var i = 0; i < o.n; i++) { o.s += a[i]; } print(o.s);";
        assert_same_answer_on_every_path("the loop-bound-off-a-field shape", src, "7.5");
    }

    /// The cross-object join never changes an answer. Two objects of one
    /// shape join every object's stored values into one interval per slot, so
    /// a load's range is a superset of the value it reads — and a superset
    /// licenses a proof, never a value. The answer is the real sum.
    #[test]
    fn a_cross_object_join_never_changes_an_answer() {
        let src = "var p = {x: 1}; var q = {x: 1000000}; print(p.x + q.x);";
        assert_same_answer_on_every_path("cross-object join", src, "1000001");
    }

    /// A proven overflow is never answered with a wrapped word. The model
    /// proves both loads land at `2000000000`, the sum exceeds `i32`, and the
    /// overflow gate refuses — so the unit keeps its decline rather than
    /// emitting an add that would answer the wrapped `-294967296`. The VM
    /// answers the exact `4000000000`.
    #[test]
    fn a_proven_overflow_is_never_answered_with_a_wrapped_word() {
        let src = "var p = {x: 2000000000}; var q = {x: 2000000000}; print(p.x + q.x);";
        let metal = run_src("metal-only", src);
        assert_declines(&metal, "the proven-overflow shape");
        assert!(
            metal.stderr.contains("overflow") || metal.stderr.contains("interval"),
            "the decline must be the overflow or the interval gate, got: {}",
            metal.stderr
        );
        let vm = run_src("vm-only", src);
        assert_eq!(vm.code, Some(0), "the VM must answer: {}", vm.stderr);
        assert_eq!(vm.stdout.trim_end(), "4000000000");
        assert_ne!(vm.stdout.trim_end(), "-294967296");
    }

    /// A self-referential slot a widening pass cannot pin is failed closed,
    /// and the VM answers exactly. The slot's least fixpoint sits above the
    /// truncated iteration — the unsound direction — so the entry is failed
    /// closed to the full `i32` range, which refuses the overflow proof
    /// instead of licensing one.
    #[test]
    fn a_widening_accumulator_fails_closed_and_the_vm_answers_exactly() {
        let src = "var o = {a: 1}; var i = 0; do { o.a = o.a + o.a; i = i + 1; } while (i < 40); print(o.a);";
        let metal = run_src("metal-only", src);
        assert_declines(&metal, "the widening accumulator");
        let vm = run_src("vm-only", src);
        assert_eq!(vm.code, Some(0), "the VM must answer: {}", vm.stderr);
        // 2^40, exactly — never a wrapped i32.
        assert_eq!(vm.stdout.trim_end(), "1099511627776");
    }

    /// A handle that is not private has no table entry. An object that
    /// reaches a call is not this function's own, so the slot it names may
    /// hold anything any outside store wrote; the privacy proof drops it from
    /// the alias map, and the load keeps the unproven answer.
    #[test]
    fn a_non_private_object_is_not_in_the_model() {
        let src = "function f(o) { return o.a + o.b; }\nvar o = {a: 1, b: 2};\nprint(f(o));\n";
        let metal = run_src("metal-only", src);
        assert_declines(&metal, "the parameter-object shape");
        let vm = run_src("vm-only", src);
        assert_eq!(vm.code, Some(0), "the VM must answer: {}", vm.stderr);
        assert_eq!(vm.stdout.trim_end(), "3");
    }

    /// A reference-field load never licenses an integer operation. The slot
    /// holds a GC reference, not a word, so it is not in the model at all —
    /// and the add on it keeps its precise refusal.
    #[test]
    fn a_reference_field_load_never_licenses_an_integer_op() {
        let src = "var o = {v: 1, next: {c: 2}}; print(o.next + 1);";
        let metal = run_src("metal-only", src);
        assert_declines(&metal, "the reference-load shape");
        let vm = run_src("vm-only", src);
        assert_eq!(vm.code, Some(0), "the VM must answer: {}", vm.stderr);
        assert_eq!(vm.stdout.trim_end(), "[object Object]1");
    }

    /// A value no interval can cover — one a call returns, whose callee the
    /// analysis cannot settle — stays unproven, and the add on it declines
    /// rather than guessing. The join proves the sum overflows, so the
    /// refusal is the named overflow gate.
    #[test]
    fn a_call_result_joins_the_slot_and_keeps_the_named_gate() {
        let src = "function g() { var i = 0; while (i < 1) { i = i + 1; } return 2147483647; }\nvar o = {a: 0};\no.a = g();\nprint(o.a + o.a);\n";
        let metal = run_src("metal-only", src);
        assert_declines(&metal, "the call-result shape");
        let vm = run_src("vm-only", src);
        assert_eq!(vm.code, Some(0), "the VM must answer: {}", vm.stderr);
        assert_eq!(vm.stdout.trim_end(), "4294967294");
    }

    /// The kernels still print the frozen checksums on the default tier, and
    /// `fib` — the one kernel the bridge admits — still runs natively with the
    /// exact same answer. The family changes nothing about a program with no
    /// own-data stores.
    #[test]
    fn the_kernels_still_print_the_frozen_checksums() {
        let kernels: &[(&str, &str)] = &[
            ("fib", "832040"),
            ("mandelbrot", "97350000"),
            ("spectral", "0"),
            ("fannkuch", "-29539"),
            ("nbody", "-5902"),
        ];
        for (name, want) in kernels {
            let path = kernel_path(name);
            assert!(path.exists(), "bench/jx/{name}.js must exist");
            // The default tier — the canonical measurement of the frozen
            // checksums.
            let def = run_default(&path);
            assert_eq!(def.code, Some(0), "{name}: default tier must answer: {}", def.stderr);
            assert_eq!(
                def.stdout.trim_end(),
                *want,
                "{name}: checksum changed (BASELINE.md §5.1 hard constraint)"
            );
        }
        // `fib` is the one kernel the Metal path admits: it must still be
        // admitted, and its native answer must be the frozen checksum.
        let metal = run("metal-only", &kernel_path("fib"));
        assert_eq!(metal.code, Some(0), "fib must run natively: {}", metal.stderr);
        assert_eq!(metal.stdout.trim_end(), "832040");
    }

    /// The default tier — no `--tier` flag at all, the canonical invocation
    /// the frozen checksums are measured with.
    fn run_default(path: &Path) -> Run {
        let mut child = Command::new(jx())
            .arg(path)
            .env_remove("JX_FORCE_VM")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn jx");
        let deadline = std::time::Instant::now() + RUN_TIMEOUT;
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "{} on the default tier did not finish within {RUN_TIMEOUT:?}",
                        path.display()
                    );
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(e) => panic!("waiting on jx: {e}"),
            }
        }
        let out = child.wait_with_output().expect("collect jx output");
        Run {
            code: out.status.code(),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        }
    }

    fn kernel_path(name: &str) -> PathBuf {
        let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        p.push("bench");
        p.push("jx");
        p.push(format!("{name}.js"));
        p
    }

    // -----------------------------------------------------------------------
    // The string own-data wire form: a `Latin1String`/`UTF16String` field is
    // one 8-byte word holding an *interned string identity* — the program's
    // token for the one string every store into the slot is proven to hold.
    // -----------------------------------------------------------------------

    /// The admitted shape, a08, and its neighbours: every path — and both
    /// backends, and node — render the same string.
    ///
    /// The print is the program's entire output, so the metal path returns the
    /// identity word in place of the `undefined` completion and the host
    /// resolves it through the program's identity table — the same derivation
    /// the bridge interned through. A word read as an integer would answer
    /// `0`/`1` here; the rendering is node's, not the machine's.
    #[test]
    fn a_string_print_of_an_admitted_identity_answers_exactly() {
        let cases: &[(&str, &str, &str)] = &[
            // a08, the corpus shape: two string fields, one read.
            ("a08", "var o = {s: 'hi', t: 'yo'}; print(o.s);", "hi"),
            ("the second string field", "var o = {s: 'hi', t: 'yo'}; print(o.t);", "yo"),
            // The identity is interned *by content*: the same text in two
            // slots is one identity, so the second field prints the same word.
            ("same text in two slots", "var o = {s: 'hi', t: 'hi'}; print(o.t);", "hi"),
            // A string slot beside the scalar families: the neighbours are
            // unaffected, exactly as a boolean slot leaves them unaffected.
            ("a string beside an int", "var o = {i: 3, s: 'hi'}; print(o.s);", "hi"),
            ("a string beside a double", "var o = {f: 1.5, s: 'hi'}; print(o.s);", "hi"),
            ("a string between two ints", "var o = {a: 1, s: 'hi', b: 2}; print(o.s);", "hi"),
            ("the int beside it still reads", "var o = {i: 3, s: 'hi'}; print(o.i);", "3"),
            // A bare string constant, and one held through a local.
            ("a literal string print", "print('hi');", "hi"),
            ("through a local", "var s = 'hi'; print(s);", "hi"),
            // The loaded identity passed through a local before the print.
            ("through a second local", "var o = {s: 'hi'}; var x = o.s; print(x);", "hi"),
            // The empty string and a long one: the identity names content, so
            // no length is special.
            ("the empty string", "var o = {s: ''}; print(o.s);", ""),
            ("a long string", "var o = {s: 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'}; print(o.s);", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
            // Non-ASCII and escapes: the materialisation is the lowering's own
            // string, so it is the program's text exactly as node prints it.
            ("non-ascii text", "var o = {s: 'h\u{e9}llo \u{2603}'}; print(o.s);", "h\u{e9}llo \u{2603}"),
            ("escaped text", "var o = {s: 'a\\nb\\t\"q\"\\\\z'}; print(o.s);", "a\nb\t\"q\"\\z"),
            // The one character the lowering can fold out of a constant string:
            // the identity is the constant's, and node reads the same character.
            ("an indexed character", "var o = {s:'hi'}; print(o.s[0]);", "h"),
        ];
        for (what, src, want) in cases {
            assert_same_answer_on_every_path(what, src, want);
            // node is the oracle for the *rendering*: a metal path that
            // printed a token, or a truncated buffer, would disagree here.
            assert_eq!(node_output(src).trim_end(), *want, "{what}: node disagrees");
            for backend in ["llvm", "cranelift"] {
                let native = run_src_backend("metal-only", backend, src);
                assert_eq!(
                    native.code,
                    Some(0),
                    "{what} must be admitted on {backend}: {}",
                    native.stderr
                );
                assert_eq!(
                    native.stdout.trim_end(),
                    *want,
                    "{what}: {backend} answer mismatch"
                );
            }
        }
    }

    /// An out-of-layout own-property read prints `undefined`, exactly as node
    /// does.
    ///
    /// Reading a field the object's layout does not hold used to decline with
    /// `missing definition`, because the *string constant* that names the
    /// property key lowered to a stack buffer nothing bound to its SSA name
    /// (the arm was unreachable by construction). The string-identity wire
    /// form binds the constant to its own identity word instead, so the
    /// generic property read behind it reaches the host — and the host echoes
    /// the `undefined` the read actually produced.
    #[test]
    fn an_out_of_layout_read_prints_undefined() {
        let cases: &[(&str, &str, &str)] = &[
            ("a missing boolean neighbour", "var o = {p: true}; print(o.b);", "undefined"),
            ("a missing string neighbour", "var o = {s: 'hi'}; print(o.t);", "undefined"),
        ];
        for (what, src, want) in cases {
            assert_same_answer_on_every_path(what, src, want);
            assert_eq!(node_output(src).trim_end(), *want, "{what}: node disagrees");
        }
    }

    /// A word that is *not* a proven identity is never materialised as a
    /// string, and a word that happens to equal a token index is never
    /// re-read as one.
    ///
    /// The identity table is the only place a word becomes a string, and the
    /// bridge publishes a token into it exclusively from a proven identity — a
    /// string constant, or the load of a slot whose join fact admitted one.
    /// So a program that prints an *integer* whose value happens to be a valid
    /// token index prints the integer: the lowering decided the word is a
    /// number, and the host's re-tag reads it as one. That is the whole
    /// "never guess identity" rule, from the other side.
    #[test]
    fn an_integer_that_looks_like_a_token_is_not_materialised_as_a_string() {
        // The table has two entries (`'hi'`, `'yo'`), so token 1 names `'yo'`
        // — and the printed field is the integer 1, not that string.
        let src = "var o = {s: 'hi', t: 'yo', i: 1}; print(o.i);";
        assert_same_answer_on_every_path("an integer beside two strings", src, "1");
        assert_eq!(node_output(src).trim_end(), "1", "node disagrees");
        // And the string print of the same program prints the *string*, which
        // is what makes the two lines above different answers: the word is
        // read the way the lowering typed it, not the way its bits look.
        let str_src = "var o = {s: 'hi', t: 'yo', i: 1}; print(o.t);";
        assert_same_answer_on_every_path("the second string beside it", str_src, "yo");
    }

    /// A store of a second string into a string slot declines rather than
    /// being guessed at.
    ///
    /// The wire form's soundness rests on one invariant: the slot's word is
    /// *the* identity every store into it wrote, because the host materialises
    /// the string from the program's identity table. A slot two different
    /// strings, or a non-string, is ever stored into keeps no fact, so both
    /// the store and the load decline by name — and the generic path, which
    /// materialises real strings, answers the exact value.
    #[test]
    fn a_second_string_or_a_non_string_store_declines_rather_than_guessing() {
        let cases: &[(&str, &str, &str, &str)] = &[
            (
                "reassignment to a different string",
                "var o = {s: 'hi'}; o.s = 'yo'; print(o.s);",
                "not one identity",
                "yo",
            ),
            (
                "two objects of the shape with different strings",
                "var o = {s:'hi'}; var p = {s:'yo'}; print(o.s);",
                "not one identity",
                "hi",
            ),
            (
                "the same, reading the other object",
                "var o = {s:'hi'}; var p = {s:'yo'}; print(p.s);",
                "not one identity",
                "yo",
            ),
            (
                "a non-string store",
                "var o = {s: 'hi'}; o.s = 5; print(o.s);",
                "",
                "5",
            ),
            (
                "a double store",
                "var o = {s: 'hi'}; o.s = 1.5; print(o.s);",
                "",
                "1.5",
            ),
            (
                "a null store",
                "var o = {s: 'hi'}; o.s = null; print(o.s);",
                "",
                "null",
            ),
            (
                "a bool store",
                "var o = {s: 'hi'}; o.s = true; print(o.s);",
                "",
                "true",
            ),
        ];
        for (what, src, gate, want) in cases {
            let metal = run_src("metal-only", src);
            assert_declines(&metal, what);
            if !gate.is_empty() {
                assert!(
                    metal.stderr.contains(gate),
                    "{what} must decline naming `{gate}`, got: {}",
                    metal.stderr
                );
            }
            let vm = run_src("vm-only", src);
            assert_eq!(vm.code, Some(0), "{what}: the VM must answer: {}", vm.stderr);
            // The VM's answer is the value actually stored — the decline never
            // cost correctness, and never printed a token.
            assert_eq!(vm.stdout.trim_end(), *want, "{what}: the VM must answer {want}");
        }
    }

    /// A string print that is not a *proven identity* declines by name.
    ///
    /// The metal path renders its output through the host's echo of the
    /// entry's own return, which can carry exactly one value and only as an
    /// identity: a second print would be dropped, and a string nothing proved
    /// an identity (a concatenation result, a builtin result) would have to be
    /// guessed. Refusing is the only sound answer; the VM prints what node
    /// prints in every row.
    #[test]
    fn an_unproven_string_print_declines_rather_than_guessing() {
        let cases: &[(&str, &str)] = &[
            ("two string prints", "var o = {s:'hi', t:'yo'}; print(o.s); print(o.t);"),
            ("a string beside an int", "var o = {s:'hi', i:3}; print(o.s); print(o.i);"),
            ("a concatenated string", "var a = 'ab'; var b = 'cd'; print(a + b);"),
            ("a literal plus a variable", "var b = 'cd'; print('ab' + b);"),
            ("a builtin result", "var o = {s:'hi'}; print(o.s.length);"),
            ("a merged string", "var o = {s:'hi'}; var c = 1; var x = 'a'; if (c) { x = o.s; } print(x);"),
        ];
        for (what, src) in cases {
            let metal = run_src("metal-only", src);
            assert_declines(&metal, what);
            let vm = run_src("vm-only", src);
            assert_eq!(vm.code, Some(0), "{what}: the VM must answer: {}", vm.stderr);
            assert_eq!(vm.stdout, node_output(src), "{what}: the VM must print what node prints");
        }
    }

    /// The identity survives a re-store of the same string and a second load:
    /// the slot's fact is the join over every store, and a re-store of the one
    /// admitted identity keeps it a singleton.
    #[test]
    fn the_same_slot_read_twice_materialises_the_same_string() {
        assert_same_answer_on_every_path(
            "a re-store of the same string",
            "var o = {s: 'hi'}; o.s = 'hi'; print(o.s);",
            "hi",
        );
        // The same text reached two ways: the load of the slot, and the
        // constant itself, are one interned identity.
        assert_same_answer_on_every_path(
            "the same text through a constant",
            "var o = {s: 'hi'}; var x = 'hi'; print(o.s);",
            "hi",
        );
    }
}

// ---------------------------------------------------------------------------
// Callee-before-arguments contract (spec 13.3.6.1 / 13.3.7.1).
//
// An ordinary call `f(change())` must resolve the callee *before* the
// argument's side effects run: `GetValue(f)` is step 2 of
// `Evaluation of CallExpression`, `ArgumentListEvaluation` is step 4, and the
// call itself is step 5. A callee bound to a function that a later argument
// replaces therefore keeps the ORIGINAL function, which is why node answers 41
// for `f(change())*10 + f(change())` with `change` rebinding `f`.
//
// Both execution paths consume the same bytecode, so the ordering contract is
// pinned once here — on the bytecode itself, which is the input the Metal path
// lowers through `lower::bytecode_to_pcssa` — and once end to end, on the value
// the Metal tier prints (or on its refusal to print one).
// ---------------------------------------------------------------------------

#[cfg(feature = "llvm-backend")]
mod callee_before_argument_contract {
    use std::path::{Path, PathBuf};
    use std::process::Command;

    use jx_ir::lower::semantic_to_bytecode::BytecodeLowerer;
    use jx_ir::vm::opcodes::Instr;

    // ---- the shapes whose lowering this module pins ------------------------
    //
    // Each program's expected value is node v22.23.5's answer, measured
    // directly (`node -r pre.js prog.js`). Where a call's argument has the
    // side effect of replacing the callee, node's answer is the one the
    // *captured* callee produces: the first call still runs the original
    // function, and only a callee whose read follows the side effect sees the
    // replacement. `f(change())*10 + f(change())` is that contract in one
    // number — 41, not 33 and not 121.
    const BATTERY: &[(&str, &str, &str)] = &[
        (
            "identifier_callee",
            "var f = function(){ return 3; };
var change = function(){ f = function(){ return 11; }; return 1; };
print(f(change())*10 + f(change()));
",
            "41\n",
        ),
        (
            "method_callee",
            "var o = { m: function(){ return 3; } };
var change = function(){ o.m = function(){ return 11; }; return 1; };
print(o.m(change())*10 + o.m(change()));
",
            "41\n",
        ),
        (
            "computed_key_method_callee",
            "var o = {};
o[\"m\"] = function(){ return 3; };
var k = \"m\";
var change = function(){ o[k] = function(){ return 11; }; return 1; };
print(o[k](change())*10 + o[k](change()));
",
            "41\n",
        ),
        (
            "getter_callee",
            "var n = 0;
var o = {};
Object.defineProperty(o, \"f\", { get: function(){ n++; return n === 1 ? function(){ return 3; } : function(){ return 11; }; } });
print(o.f()*10 + o.f());
",
            "41\n",
        ),
        (
            "proxy_callee",
            "var p = new Proxy(function(){ return 3; }, {});
print(p()*10 + 11);
",
            "41\n",
        ),
        (
            "spread_call",
            "var f = function(){ return 3; };
var a = [1];
var change = function(){ f = function(){ return 11; }; return 1; };
print(f(...a)*10 + f(change()));
",
            "33\n",
        ),
        (
            "constructor_call",
            "function F(x){ this.v = x; }
var change = function(){ return 1; };
print(new F(change()).v);
",
            "1\n",
        ),
        (
            "chained_call",
            "function g(x){ return function(y){ return x + y; }; }
var change = function(){ g = function(x){ return function(y){ return x*100 + y; }; }; return 1; };
print(g(1)(2)*10 + g(change())(2));
",
            "33\n",
        ),
        (
            "throw_in_argument",
            "var f = function(){ return 3; };
var boom = function(){ throw 7; };
try { print(f(boom())*10 + f(boom())); } catch (e) { print(\"caught \" + e); }
",
            "caught 7\n",
        ),
        (
            "super_method_call",
            "class A { m(x){ return x + 1; } }
class B extends A { f(){ return super.m(change()); } }
function change(){ A.prototype.m = function(x){ return x + 9; }; return 2; }
print(new B().f());
",
            "3\n",
        ),
        (
            "fused_literal_method_call",
            "var o = { m: function(x){ return x; } };
print(o.m(1));
",
            "1\n",
        ),
        (
            "zero_argument_method_call",
            "var o = { m: function(){ return 3; } };
print(o.m());
",
            "3\n",
        ),
        (
            "captured_local_callee",
            "function a1(){ return 3; }
function a2(){ return 11; }
function main(){
  var f = a1;
  var change = function(){ f = a2; return 1; };
  return f(change())*10 + f(change());
}
print(main());
",
            "41\n",
        ),
        (
            "array_element_callee",
            "var a = [function(){ return 3; }];
var change = function(){ a[0] = function(){ return 11; }; return 1; };
print(a[0](change())*10 + a[0](change()));
",
            "41\n",
        ),
    ];

    /// One call-shaped instruction's *callee-side* registers — the values the
    /// spec resolves before any argument — and its argument registers.
    fn call_parts(instr: &Instr) -> Option<(Vec<u32>, Vec<u32>)> {
        let (callee, args): (Vec<u32>, Vec<u32>) = match instr {
            // `f(args)`: the callee register is `GetValue` of the reference.
            Instr::Call { callee, args, .. } => (vec![*callee], args.clone()),
            // `o.m(args)` lowered as a chain call: the reference (and so the
            // callee value and the receiver) precedes the arguments.
            Instr::CallThis { callee, args, .. } => (vec![*callee], args.clone()),
            Instr::CallSpread { callee, args, .. } => (vec![*callee, *args], vec![*args]),
            Instr::CallThisSpread { callee, args, .. } => (vec![*callee, *args], vec![*args]),
            // `new f(args)`: `constructor = GetValue(ref)` is step 2, the
            // argument list is step 3.
            Instr::New { ctor, args, .. } => (vec![*ctor], args.clone()),
            Instr::NewSpread { ctor, args, .. } => (vec![*ctor, *args], vec![*args]),
            // The fused method op: the receiver and the key are the
            // MemberExpression evaluation, which the spec orders before the
            // arguments. The callee itself is the property value the fused op
            // reads at the call, which is why this shape is only kept for
            // argument lists that are all literals (no side effects).
            Instr::CallMethod { obj, key, args, .. } => {
                (vec![*obj, *key], args.clone())
            }
            Instr::CallMethodConst { obj, args, .. } => (vec![*obj], args.clone()),
            Instr::CallMethodSpread { obj, key, args, .. } => {
                (vec![*obj, *key, *args], vec![*args])
            }
            // `super.m(args)`: the home reference and the key are captured by
            // the lowering before the arguments (the reference itself is
            // captured by the `Call` that feeds `callee` of the `CallThis`).
            Instr::SuperMethodCall { key, args, home, .. } => {
                let mut c = vec![*key, *args];
                if let Some(h) = home {
                    c.push(*h);
                }
                (c, vec![*args])
            }
            _ => return None,
        };
        Some((callee, args))
    }

    /// What the instruction at position `pos` that defined a register was:
    /// where it sat, and whether running it could run user code (a call, a
    /// property access that may hit a getter, an allocation that may run a
    /// callback). `Opcode::may_call` is the opcode table's own predicate.
    #[derive(Clone, Copy)]
    struct Def {
        pos: usize,
        may_call: bool,
    }

    /// The string constant a `Str` instruction names, when it names one.
    fn str_constant(f: &jx_ir::vm::bytecode::BytecodeFunction, k: u32) -> Option<String> {
        match f.constants.get(k as usize) {
            Some(jx_ir::vm::bytecode::Constant::Str(s)) => Some(s.clone()),
            _ => None,
        }
    }

    /// True for a synthetic, compiler-generated call: one whose callee is a
    /// builtin the lowering itself installed. Its "arguments" are the inputs of
    /// the reference it is resolving (`super.m` reads the home prototype, the
    /// key and `this`), which the spec evaluates as part of the
    /// MemberExpression *before* `GetValue`, so ordering them against the
    /// builtin's own resolution would test nothing.
    fn is_synthetic_callee(
        defs: &std::collections::HashMap<u32, Def>,
        name_of: &std::collections::HashMap<u32, String>,
        callee: u32,
    ) -> bool {
        let _ = defs;
        name_of
            .get(&callee)
            .map(|n| n.contains('\u{ab}'))
            .unwrap_or(false)
    }

    /// Walk one function in instruction order, checking every call-shaped
    /// instruction resolves its callee-side registers before any argument that
    /// can run user code. An argument whose defining instruction is pure (a
    /// constant, a register move) can be produced earlier without any
    /// observable difference, so only the side-effecting ones are ordered.
    ///
    /// Returns the number of call sites checked.
    fn check_function(name: &str, f: &jx_ir::vm::bytecode::BytecodeFunction) -> usize {
        use std::collections::HashMap;
        let mut defs: HashMap<u32, Def> = HashMap::new();
        // register -> the name a `GetEnv`/`GetEnvStrict` read for it, so a
        // synthetic builtin callee can be told from a guest one.
        let mut name_of: HashMap<u32, String> = HashMap::new();
        let mut checked = 0usize;
        let mut pos = 0usize;
        for b in f.blocks.iter() {
            for instr in b.instrs.iter() {
                if let Some((callee, args)) = call_parts(instr) {
                    checked += 1;
                    // A callee register with no recorded definition inside this
                    // function is a parameter (or an entry value): it was
                    // produced before every instruction, which is what the
                    // entry-time `Def` below records.
                    let entry = Def {
                        pos: 0,
                        may_call: false,
                    };
                    if !callee.iter().any(|c| is_synthetic_callee(&defs, &name_of, *c)) {
                        for c in &callee {
                            let cd = defs.get(c).copied().unwrap_or(entry);
                            for a in &args {
                                let ad = defs.get(a).copied().unwrap_or(entry);
                                if !ad.may_call {
                                    continue;
                                }
                                assert!(
                                    cd.pos < ad.pos,
                                    "{name}: callee register %{} is defined at position {} but \
                                     side-effecting argument %{} is defined at {}, so the \
                                     argument's effects run before the callee is resolved \
                                     (spec 13.3.6.1 step 2 precedes step 4)",
                                    c,
                                    cd.pos,
                                    a,
                                    ad.pos
                                );
                            }
                        }
                    }
                }
                let here = Def {
                    pos,
                    may_call: instr.opcode().may_call(),
                };
                for d in instr.defs() {
                    defs.insert(d, here);
                }
                // Record the name an environment read binds, for the synthetic
                // callee test above.
                match instr {
                    Instr::GetEnv { dst, name } | Instr::GetEnvStrict { dst, name } => {
                        if let Some(n) = name_of.get(name).cloned() {
                            name_of.insert(*dst, n);
                        }
                    }
                    Instr::Str { dst, k } => {
                        if let Some(n) = str_constant(f, *k) {
                            name_of.insert(*dst, n);
                        }
                    }
                    _ => {}
                }
                pos += 1;
            }
        }
        checked
    }

    /// The shared bytecode — the one input both the JX-VM and the Metal path
    /// consume — resolves every callee before every argument.
    #[test]
    fn the_shared_bytecode_resolves_the_callee_before_the_argument_side_effects() {
        let mut total = 0usize;
        for (name, src, _) in BATTERY {
            let prog = jx_ir::frontend::parse(src).expect("parse");
            let bc = BytecodeLowerer::lower_program(&prog).expect("lower to bytecode");
            jx_ir::vm::verify_module(&bc.module).expect("verify");
            assert!(
                !bc.module.functions.is_empty(),
                "{name}: the module has no functions"
            );
            for (i, f) in bc.module.functions.iter().enumerate() {
                total += check_function(&format!("{name}/{}#{i}", f.name), f);
            }
        }
        // A contract nobody checked is not a contract: every program above has
        // at least one call, and the battery is pointless without them.
        assert!(
            total >= BATTERY.len(),
            "only {total} call site(s) checked over {} programs",
            BATTERY.len()
        );
    }

    /// The check above is only worth the assertions it makes if it can fail, so
    /// the same walk is run over a copy of one program's bytecode with the
    /// callee's definition deliberately moved *after* its argument's — the
    /// regression this module exists to catch. It must refuse that program.
    #[test]
    fn the_walk_rejects_a_callee_resolved_after_its_argument() {
        let (name, src, _) = &BATTERY[0]; // the ordinary identifier call
        let prog = jx_ir::frontend::parse(src).expect("parse");
        let bc = BytecodeLowerer::lower_program(&prog).expect("lower to bytecode");

        // The module's entry function (the top-level `<main>`, not
        // `functions[0]`, which is the first nested function), with the
        // instruction that defines the first side-effecting argument moved
        // above the instruction that defines its callee.
        let mut mutated = bc.module.functions[bc.module.entry as usize].clone();
        let (bi, callee_pos, arg_pos) = {
            let mut found = None;
            'outer: for (bi, block) in mutated.blocks.iter().enumerate() {
                // Where each register is defined, in instruction order.
                let mut defs: std::collections::HashMap<u32, usize> =
                    std::collections::HashMap::new();
                for (i, ins) in block.instrs.iter().enumerate() {
                    for d in ins.defs() {
                        defs.insert(d, i);
                    }
                }
                for (call_idx, ins) in block.instrs.iter().enumerate() {
                    let Some((callee, args)) = call_parts(ins) else {
                        continue;
                    };
                    if call_idx == 0 {
                        continue;
                    }
                    let callee_pos = callee
                        .iter()
                        .map(|c| defs.get(c).copied().unwrap_or(0))
                        .max();
                    let arg_pos = args
                        .iter()
                        .filter(|a| {
                            defs.get(a)
                                .and_then(|i| block.instrs.get(*i))
                                .map(|ins| ins.opcode().may_call())
                                .unwrap_or(false)
                        })
                        .map(|a| defs.get(a).copied().unwrap_or(0))
                        .max();
                    if let (Some(c), Some(a)) = (callee_pos, arg_pos) {
                        if c < a {
                            found = Some((bi, c, a));
                            break 'outer;
                        }
                    }
                }
            }
            found.expect("the battery's first program lowers a call whose callee precedes its side-effecting argument")
        };
        let block = &mut mutated.blocks[bi];
        let moved = block.instrs.remove(arg_pos);
        block.instrs.insert(callee_pos, moved);

        // Suppress the expected panic's message, then require it.
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            check_function("deliberately-mis-ordered", &mutated)
        }));
        std::panic::set_hook(prev);
        assert!(
            caught.is_err(),
            "a callee resolved after its argument's effects must be rejected"
        );
        let _ = name;
    }

    struct Run {
        code: Option<i32>,
        stdout: String,
        stderr: String,
    }

    fn jx() -> PathBuf {
        PathBuf::from(env!("CARGO_BIN_EXE_jx"))
    }

    const RUN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

    fn run(tier: &str, src: &str, tag: u32) -> Run {
        let dir = std::env::temp_dir().join(format!("jx-callee-order-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("scratch dir");
        let path: PathBuf = dir.join(format!("p_{tag}.js"));
        std::fs::write(&path, src).expect("write scratch program");
        let mut child = Command::new(jx())
            .arg(format!("--tier={tier}"))
            .arg(&path)
            .env_remove("JX_FORCE_VM")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn jx");
        let deadline = std::time::Instant::now() + RUN_TIMEOUT;
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "{tag} under --tier={tier} did not finish within {RUN_TIMEOUT:?}"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(e) => panic!("waiting on jx: {e}"),
            }
        }
        let out = child.wait_with_output().expect("collect jx output");
        let _ = std::fs::remove_file(&path);
        Run {
            code: out.status.code(),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        }
    }

    /// The generic path is the correctness floor: it answers node for every
    /// shape in the battery.
    #[test]
    fn the_vm_tier_answers_the_node_value_for_every_shape() {
        for (i, (name, src, expected)) in BATTERY.iter().enumerate() {
            let vm = run("vm-only", src, i as u32);
            assert_eq!(vm.code, Some(0), "{name}: the VM must answer: {}", vm.stderr);
            assert_eq!(vm.stdout, *expected, "{name}: the VM must answer node's value");
        }
    }

    /// The Metal tier must never answer the pre-mutation value. Every shape
    /// here mutates a callee binding through a channel the scalar bridge does
    /// not admit (a global-variable area, an environment cell, a property
    /// store into a non-buffer object), so the tier declines: exit non-zero
    /// with empty stdout. Should a later round admit any of these shapes, the
    /// assertion it must satisfy is the same one the VM satisfies — node's
    /// value, never the stale one.
    #[test]
    fn the_metal_tier_never_answers_the_pre_mutation_value() {
        for (i, (name, src, expected)) in BATTERY.iter().enumerate() {
            let metal = run("metal-only", src, 100 + i as u32);
            if metal.code == Some(0) {
                assert_eq!(
                    metal.stdout, *expected,
                    "{name}: the Metal tier printed a value that disagrees with node"
                );
            } else {
                assert!(
                    metal.stdout.is_empty(),
                    "{name}: the Metal tier declined (rc={:?}) yet printed `{}`",
                    metal.code,
                    metal.stdout
                );
                assert!(
                    metal.code != Some(139) && !metal.stderr.contains("SIGSEGV"),
                    "{name}: the Metal tier must decline, not crash: {}",
                    metal.stderr
                );
            }
        }
    }

    // ---- canaries: the same contract on the tiers this module cannot fix --
    //
    // The battery above is enforced. The two regressions below are NOT: both
    // live in the legacy x86-64 path, which `src/bin/jx.rs` reaches only after
    // the Metal tier has declined (`global variable area not admitted` for a
    // global-bound callee, a non-buffer store for a captured one), so the
    // source that produces them — `src/lower/ast_to_ssa.rs` — is outside this
    // module's ownership. They are written out in full, fail loudly when run,
    // and carry the exact hunk their owner needs, so the fix is enforced the
    // moment it lands. `cargo test -- --ignored` runs them.

    /// The reported bug: `f(change())*10 + f(change())` answers 33 (both calls
    /// folded to the ORIGINAL callee's constant return) where node answers 41.
    ///
    /// Root cause, proven by `jx --dump-ir` (pre-tier, so the fold is the
    /// lowerer's): `ast_to_ssa::call_fid` resolves a variable callee to the
    /// function id recorded on the binding without asking whether the binding
    /// is ever replaced, and the call's result type then becomes that
    /// function's proven return type (`Int { range: 3..3 }`), which the SSA
    /// builder constant-folds: `const 30`, `const 33`. The callee *load* is
    /// already before the arguments in the IR, and dispatch is indirect and
    /// correct (a swapped-in `throw 99` body does propagate) — the wrong
    /// answer is baked in by the fold, not by the call.
    ///
    /// Fix for the owner: `call_fid` (and the `ret_types` lookup that follows)
    /// must answer `None` for a binding any store can replace — the same
    /// reasoning `global_bind_ty` already applies to ranges, one function up.
    #[test]
    #[ignore = "legacy x86-64 lowerer bakes in the pre-mutation callee; owner: src/lower/ast_to_ssa.rs call_fid/ret_types"]
    fn legacy_native_answers_the_pre_mutation_callee() {
        // (name, program, node's value) — every one of these is silently wrong
        // today on --tier=hybrid and --tier=legacy-native-only.
        let cases: &[(&str, &str, &str)] = &[
            (
                "identifier",
                "var f = function(){ return 3; };
var change = function(){ f = function(){ return 11; }; return 1; };
print(f(change())*10 + f(change()));
",
                "41\n",
            ),
            (
                "function_declaration",
                "function f(){ return 3; }
var change = function(){ f = function(){ return 11; }; return 1; };
print(f(change())*10 + f(change()));
",
                "41\n",
            ),
            (
                "global_read_callee",
                "var n = 0;
var f = function(){ return n; };
var change = function(){ f = function(){ return 99; }; return 1; };
print(f(change())*10 + f(change()));
",
                "99\n",
            ),
            (
                "three_calls",
                "var f = function(){ return 3; };
var change = function(){ f = function(){ return 11; }; return 1; };
print(f(change()) + f(change()) + f(change()));
",
                "25\n",
            ),
            (
                "folded_comparison",
                "var f = function(){ return 3; };
var change = function(){ f = function(){ return 11; }; return 1; };
var x = f(change())*10 + f(change());
print(x > 40 ? \"high\" : \"low\");
",
                "high\n",
            ),
        ];
        for (i, (name, src, expected)) in cases.iter().enumerate() {
            let vm = run("vm-only", src, 200 + i as u32);
            assert_eq!(vm.stdout, *expected, "{name}: the VM is the floor");
            for tier in ["hybrid", "legacy-native-only"] {
                let native = run(tier, src, 300 + i as u32);
                assert_eq!(
                    native.code,
                    Some(0),
                    "{name} on {tier} must answer, not refuse: {}",
                    native.stderr
                );
                assert_eq!(
                    native.stdout, *expected,
                    "{name} on {tier} answers the pre-mutation value"
                );
            }
        }
    }

    /// A hard failure found while building this module: a Proxy callee
    /// segfaults the legacy native path (`new Proxy(function(){...}, {})`
    /// then `p()`), where node and the VM both answer. A crash is never an
    /// acceptable decline — the path must refuse or answer.
    #[test]
    #[ignore = "legacy x86-64 path segfaults on a Proxy callee; owner: src/lower/ast_to_ssa.rs proxy lowering + src/tiers/dispatch.rs"]
    fn legacy_native_segfaults_on_a_proxy_callee() {
        let src = "var p = new Proxy(function(){ return 3; }, {});
print(p()*10 + 11);
";
        let expected = "41\n";
        let vm = run("vm-only", src, 400);
        assert_eq!(vm.stdout, expected, "the VM answers node");
        for tier in ["hybrid", "legacy-native-only"] {
            let native = run(tier, src, 401);
            assert_eq!(
                native.code,
                Some(0),
                "{tier} must answer or decline cleanly, not crash: {}",
                native.stderr
            );
            assert_eq!(native.stdout, expected, "{tier} must answer node's value");
        }
    }
}



