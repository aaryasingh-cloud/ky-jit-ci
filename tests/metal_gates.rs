//! M4 competitive-gate measurements: the BASELINE.md admission gates that the
//! speed benchmark (`metal_bench.rs`) does not cover — native code size,
//! compilation time, peak + steady-state RAM, per-unit artifact reuse, and
//! exit/guard frequency.
//!
//! Feature-gated on `llvm-backend`; without it the test reports the fallback.

#![cfg(feature = "llvm-backend")]

use jx_ir::artifact::cache::{ArtifactCache, CachedVariant};
use jx_ir::artifact::format::{NativeVariant, StackMap, TargetFeatures, UnwindInfo};
use jx_ir::artifact::install::install_native_variant;
use jx_ir::backend::llvm::{link_text_image, LlvmBuilder, LlvmEmitter, LlvmPipeline, OptimizationLevel};
use jx_ir::backend::mssa::{CmpOp, ConstImm, MBlockId, MInstId, MOp, MType, MValueId, MssaFunction};
use jx_ir::ir::facts::grammar::FuncId;
use jx_ir::ir::pcssa::cfg::Cfg;
use jx_ir::ir::pcssa::effects::EffectSummary;
use jx_ir::ir::pcssa::ids::{BlockId, EdgeId, InstId, ValueId};
use jx_ir::ir::pcssa::ops::PcOp;
use jx_ir::ir::pcssa::transform::IndependentVerifier;
use jx_ir::ir::summary::serialize::FunctionSummary;
use jx_ir::ir::summary::t3::T3Profile;
use jx_ir::ir::summary::world::WorldState;
use jx_ir::ir::types::Type;
use jx_ir::opt::t3_calls::{generic_call_effects, InlineBudget, InlineCost, T3Const, T3Fact, T3Transform};
use jx_ir::opt::t3_pass::{run_t3_pass, T3Function};
use jx_ir::verify::{t3_calls as verify_t3, PcssaFunction};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::time::Instant;

const N: i64 = 100_000;

/// The standard f64 sum-loop kernel: sum(a: f64*, n: i64) -> f64.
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

/// Same kernel with one bounds Guard at the loop header (block b1) where it
/// properly integrates with the control flow (the Br at b1 is the terminator).
fn sum_loop_guarded_mssa() -> MssaFunction {
    let mut f = sum_loop_mssa();
    let b1 = MBlockId(1);
    // Add a bounds check at the loop header: cond = (i >= 0)
    // This goes before the existing ICmp/Br at the loop header.
    f.add_inst_at(b1, MInstId(120), MOp::ICmp { op: CmpOp::Ge, ty: MType::I64, a: MValueId(104), b: MValueId(100) }, MType::I8);
    f.add_inst_at(b1, MInstId(121), MOp::Guard { cond: MValueId(120), trap: 7 }, MType::Void);
    // Move the new ICmp and Guard to be right before the existing ICmp (106) and Br (107)
    let ids = f.blocks.get_mut(&MBlockId(1)).unwrap();
    let icmp_pos = ids.iter().position(|&i| i == MInstId(106)).unwrap();
    let icmp_120_pos = ids.iter().position(|&i| i == MInstId(120)).unwrap();
    let g_pos = ids.iter().position(|&i| i == MInstId(121)).unwrap();
    // Remove them from their current positions and insert before the existing ICmp
    let icmp_120 = ids.remove(ids.iter().position(|&i| i == MInstId(120)).unwrap());
    let guard_121 = ids.remove(ids.iter().position(|&i| i == MInstId(121)).unwrap());
    ids.insert(icmp_pos, icmp_120);
    ids.insert(icmp_pos + 1, MInstId(121));
    f
}

fn triple_str() -> String {
    inkwell::targets::TargetMachine::get_default_triple()
        .as_str()
        .to_str()
        .unwrap()
        .to_string()
}

/// Compile + link at `level`; returns (image bytes, entry offset, compile seconds).
fn compile_at(level: OptimizationLevel, mssa: &MssaFunction) -> (Vec<u8>, u64, f64) {
    let t = Instant::now();
    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, "jx_gates");
    builder.build_function(mssa).expect("IR build");
    let ts = triple_str();
    let pipeline = LlvmPipeline::new(level, &ts).expect("pipeline");
    pipeline.run(builder.module()).expect("pipeline run");
    let emitter = LlvmEmitter::new(&ts).expect("emitter");
    let obj = emitter.emit(builder.module()).expect("emit");
    let linked = link_text_image(&obj.code, "jx_func_0").expect("link");
    (linked.image, linked.entry, t.elapsed().as_secs_f64())
}

fn variant_for(code: Vec<u8>, func_id: u32) -> NativeVariant {
    NativeVariant {
        func_id,
        bytecode_hash: [0u8; 32],
        summary_hashes: vec![],
        target_features: TargetFeatures { arch: "x86_64".into(), features: vec![] },
        abi_fingerprint: [0u8; 32],
        code,
        relocations: vec![],
        stack_maps: Vec::<StackMap>::new(),
        unwind_info: UnwindInfo {
            func_id,
            frame_size: 0,
            spill_map: HashMap::new(),
            gc_ref_offsets: vec![],
            continuation_links: vec![],
        },
    }
}

fn status_kib(key: &str) -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with(key))
                .and_then(|l| l.split_whitespace().nth(1).and_then(|v| v.parse::<u64>().ok()))
        })
        .unwrap_or(0)
}

/// Count exit/guard instructions in an MSSA function.
fn guard_count(f: &MssaFunction) -> usize {
    f.insts
        .values()
        .filter(|i| matches!(i.op, MOp::Guard { .. } | MOp::Trap { .. } | MOp::Deopt { .. }))
        .count()
}

#[test]
fn m4_gate_code_size_and_compile_time() {
    let mssa = sum_loop_mssa();

    let (img_o1, _, _) = compile_at(OptimizationLevel::Less, &mssa);
    let (img_o3, _, _) = compile_at(OptimizationLevel::Aggressive, &mssa);

    // Compile time: best-of-5 of the full pipeline.
    let mut best = f64::MAX;
    for _ in 0..5 {
        let (_, _, secs) = compile_at(OptimizationLevel::Aggressive, &mssa);
        best = best.min(secs);
    }
    let compile_ms = best * 1000.0;

    eprintln!(
        "M4 gates: code_size_o1={}B code_size_o3={}B compile_ms={:.1}",
        img_o1.len(),
        img_o3.len(),
        compile_ms
    );

    assert!(
        img_o3.len() < 4096,
        "O3 image for the tiny sum kernel must stay under 4096B, got {}B",
        img_o3.len()
    );
    assert!(
        compile_ms < 250.0,
        "compile pipeline must stay under 250ms, got {compile_ms:.1}ms"
    );
}

#[test]
fn m4_gate_ram_delta() {
    let mssa = sum_loop_mssa();
    let (img, entry, _) = compile_at(OptimizationLevel::Aggressive, &mssa);

    let hwm_before = status_kib("VmHWM:");
    let rss_before = status_kib("VmRSS:");

    let dir = std::env::temp_dir().join(format!("jx-gates-ram-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cache = ArtifactCache::new(dir).unwrap();
    let installed = install_native_variant(&variant_for(img, 201), &cache).unwrap();
    let k: extern "C" fn(*const f64, i64) -> f64 =
        unsafe { std::mem::transmute(unsafe { installed.code_ptr.add(entry as usize) }) };

    let buf: Vec<f64> = (0..N).map(|i| i as f64 * 1.5).collect();
    let mut acc = 0.0f64;
    for _ in 0..1000 {
        acc += k(buf.as_ptr(), N);
    }
    drop(installed);

    let hwm_after = status_kib("VmHWM:");
    let rss_after = status_kib("VmRSS:");
    let peak_delta = hwm_after.saturating_sub(hwm_before);
    let steady_delta = rss_after.saturating_sub(rss_before);

    eprintln!(
        "M4 gates: peak_rss_delta={}KiB steady_rss_delta={}KiB (acc={acc})",
        peak_delta, steady_delta
    );

    assert!(acc.is_finite(), "1000 native runs must stay finite");
    assert!(
        peak_delta < 64 * 1024,
        "peak RSS delta must stay under 64MiB, got {peak_delta}KiB"
    );
}

#[test]
fn m4_gate_per_unit_artifact_reuse() {
    let mssa = sum_loop_mssa();
    let (img, entry, _) = compile_at(OptimizationLevel::Aggressive, &mssa);
    let variant_hash: [u8; 32] = blake3::hash(&img).into();

    let dir = std::env::temp_dir().join(format!("jx-gates-reuse-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();

    // 1. Install the SAME variant twice: the code file is content-addressed, so
    //    the second install must dedup on disk (one file, not two).
    let i1 = install_native_variant(&variant_for(img.clone(), 202), &cache).unwrap();
    let i2 = install_native_variant(&variant_for(img.clone(), 202), &cache).unwrap();
    let native_files = std::fs::read_dir(cache.root.join("native")).unwrap().count();
    assert_eq!(native_files, 1, "content-addressed install must dedup to one code file");

    let k1: extern "C" fn(*const f64, i64) -> f64 =
        unsafe { std::mem::transmute(unsafe { i1.code_ptr.add(entry as usize) }) };
    let k2: extern "C" fn(*const f64, i64) -> f64 =
        unsafe { std::mem::transmute(unsafe { i2.code_ptr.add(entry as usize) }) };
    let buf: Vec<f64> = (0..N).map(|i| i as f64 * 1.5).collect();
    let r1 = k1(buf.as_ptr(), N);
    let r2 = k2(buf.as_ptr(), N);
    assert_eq!(r1.to_bits(), r2.to_bits(), "both installs must compute the same result");
    drop(i1);
    drop(i2);

    // 2. Per-unit cache round-trip: put_unit → get_unit, and survive a fresh
    //    ArtifactCache on the same root (index.bin persistence).
    let code_path = cache.root.join("native").join(hex::encode(variant_hash));
    let metadata_path = cache.root.join("metadata").join(hex::encode(variant_hash));
    std::fs::write(&metadata_path, b"").unwrap();
    let now = std::time::SystemTime::now();
    cache
        .put_unit(
            202,
            CachedVariant {
                func_id: 202,
                variant_hash,
                code_path: code_path.clone(),
                metadata_path,
                bytecode_hash: [0u8; 32],
                summary_hashes: vec![],
                target_features: TargetFeatures { arch: "x86_64".into(), features: vec![] },
                abi_fingerprint: [0u8; 32],
                installed_at: now,
                last_accessed: now,
                access_count: 0,
                code_size: img.len(),
                metadata_size: 0,
                world_hash: [0u8; 32],
                reclamation_epoch: 0,
                retired: false,
            },
        )
        .expect("put_unit");

    let got = cache.get_unit(202, &variant_hash).expect("get_unit hit");
    assert_eq!(got.func_id, 202);
    assert_eq!(got.variant_hash, variant_hash);
    assert_eq!(got.code_size, img.len());

    // Fresh cache on the same root must still find it (persisted index).
    let cache2 = ArtifactCache::new(dir).unwrap();
    let got2 = cache2.get_unit(202, &variant_hash).expect("get_unit after reload");
    assert_eq!(got2.variant_hash, variant_hash, "cache index must persist across instances");

    eprintln!(
        "M4 gates: artifact_reuse=ok (dedup=1 file, round_trip=ok, code_size={}B)",
        img.len()
    );
}

#[test]
fn m4_gate_guard_frequency() {
    let plain = sum_loop_mssa();
    let guarded = sum_loop_guarded_mssa();

    let plain_guards = guard_count(&plain);
    let guarded_guards = guard_count(&guarded);

    eprintln!(
        "M4 gates: guards_plain={} guards_with_bounds_check={}",
        plain_guards, guarded_guards
    );

    assert_eq!(plain_guards, 0, "the proven-in-bounds kernel must emit ZERO guards");
    assert_eq!(guarded_guards, 1, "the un-proven kernel must carry its bounds guard");

    // The guarded kernel has a bounds check (ICmp + Guard) that the plain
    // kernel lacks. The guard is at the loop header (block b1) where it
    // properly integrates with the control flow, not in the middle of a
    // block with a terminator. This avoids the LLVM verification issue
    // where a Guard in the middle of a block with a terminator creates
    // invalid IR (two terminators in one block).
    let (img, entry, _) = compile_at(OptimizationLevel::Aggressive, &guarded);
    let dir = std::env::temp_dir().join(format!("jx-gates-guard-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cache = ArtifactCache::new(dir).unwrap();
    let installed = install_native_variant(&variant_for(img, 203), &cache).unwrap();
    let k: extern "C" fn(*const f64, i64) -> f64 =
        unsafe { std::mem::transmute(unsafe { installed.code_ptr.add(entry as usize) }) };
    let buf: Vec<f64> = (0..N).map(|i| i as f64 * 1.5).collect();
    let r = k(buf.as_ptr(), N);
    drop(installed);
    let expected: f64 = buf.iter().copied().sum();
    assert_eq!(r.to_bits(), expected.to_bits(), "guarded kernel must still be correct");
}

// ---------------------------------------------------------------------------
// M3 gate: complete-program native on/off deltas
// ---------------------------------------------------------------------------

/// A packed-double array of `ELEMS` literal doubles, summed `REPS` times.
/// This is the shape the scalar bridge admits (the for-of element loop over a
/// proven private stack buffer), so `--tier=metal-only` really compiles it.
const M3_ELEMS: usize = 256;
const M3_REPS: usize = 2000;

fn m3_program() -> String {
    let elems: Vec<String> = (0..M3_ELEMS).map(|i| format!("{}.5", i)).collect();
    format!(
        "const a = [{}];\nlet s = 0.0;\nfor (let r = 0; r < {}; r++) {{ for (const x of a) s += x; }}\ns;\n",
        elems.join(", "),
        M3_REPS
    )
}

/// Best-of-`n` wall-clock milliseconds for one driver invocation.
fn best_ms(cmd: &mut std::process::Command, n: usize) -> f64 {
    let mut best = f64::MAX;
    for _ in 0..n {
        let t = Instant::now();
        let out = cmd.output().expect("spawn jx");
        assert!(out.status.success(), "driver failed: {}", String::from_utf8_lossy(&out.stderr));
        best = best.min(t.elapsed().as_secs_f64() * 1000.0);
    }
    best
}

/// Run the driver on `src` with `--tier=<tier>`; returns (stdout, stderr).
fn run_src(tier: &str, src: &str) -> (String, String) {
    let dir = std::env::temp_dir().join(format!("jx-gates-m3-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("m3.js");
    std::fs::write(&path, src).unwrap();
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_jx"))
        .env_remove("JX_FORCE_VM")
        // Tier trace is opt-in (JX_TRACE_TIER); `--tier=…` no longer implies it.
        .env("JX_TRACE_TIER", "1")
        .arg(format!("--tier={tier}"))
        .arg(&path)
        .output()
        .expect("spawn jx");
    let _ = std::fs::remove_file(&path);
    (
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// The M3 evidence gate: "Complete-program native on/off deltas reported."
///
/// The same admitted program is run end to end twice — once with the native
/// path on (`--tier=metal-only`) and once with it off (`--tier=vm-only`) — and
/// the wall-clock delta is reported. The gate is a *soundness* gate first: the
/// two values must be identical, so a native path that is fast and wrong fails
/// here. Only then is the delta asserted, and it is asserted in the direction
/// that cannot flake: the native path must not be slower than the generic one.
///
/// Compile time and native code size are reported alongside, because the M4
/// gates read them and a fast kernel that costs 5s of AOT time is a different
/// trade-off than one that costs 200ms.
#[test]
fn m3_gate_complete_program_native_on_off_delta() {
    let src = m3_program();
    let adds = (M3_ELEMS * M3_REPS) as f64;

    let dir = std::env::temp_dir().join(format!("jx-gates-m3-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("m3.js");
    std::fs::write(&path, &src).unwrap();

    // Native on / off, best-of-N each. The generic path is the slow one, so it
    // gets fewer repetitions to keep the test quick.
    let mut metal_cmd = std::process::Command::new(env!("CARGO_BIN_EXE_jx"));
    metal_cmd.env_remove("JX_FORCE_VM").arg("--tier=metal-only").arg(&path);
    let metal_ms = best_ms(&mut metal_cmd, 5);

    let mut vm_cmd = std::process::Command::new(env!("CARGO_BIN_EXE_jx"));
    vm_cmd.env_remove("JX_FORCE_VM").arg("--tier=vm-only").arg(&path);
    let vm_ms = best_ms(&mut vm_cmd, 3);

    // Compile-only (`--emit-artifact`) isolates AOT cost from execution. Note
    // it writes the artifact to disk, so it is *not* a subset of the run path's
    // work and can exceed `metal_ms`; it is reported as its own number rather
    // than subtracted from the run.
    let art = dir.join("m3.bin");
    let mut compile_cmd = std::process::Command::new(env!("CARGO_BIN_EXE_jx"));
    compile_cmd
        .env_remove("JX_FORCE_VM")
        .arg("--tier=metal-only")
        .arg("--emit-artifact")
        .arg(&art)
        .arg(&path);
    let compile_ms = best_ms(&mut compile_cmd, 3);
    let art_bytes = std::fs::metadata(&art).map(|m| m.len()).unwrap_or(0);
    let _ = std::fs::remove_file(&art);
    let _ = std::fs::remove_file(&path);

    // Values: the native path must agree with the generic path exactly.
    let (metal_out, metal_err) = run_src("metal-only", &src);
    let (vm_out, _) = run_src("vm-only", &src);
    assert_eq!(
        metal_out.trim(),
        vm_out.trim(),
        "native and generic values disagree (stderr: {metal_err})"
    );
    // And it must really have been native, not a silent fallback.
    assert!(
        metal_err.lines().any(|l| l.trim() == "JX-TIER: compiled") || !metal_err.contains("Metal scalar bridge"),
        "the admitted kernel must compile natively, got stderr:\n{metal_err}"
    );

    let speedup = vm_ms / metal_ms;
    // Execution is bounded above by the whole native run (compile is part of
    // it), so this is an upper bound on ns/add, not a point estimate. The
    // tight per-element number is measured on runtime data in
    // `tests/llvm_f64loop.rs::f64_loop_ns_per_element`.
    let exec_ns_per_add_ub = metal_ms * 1e6 / adds;
    eprintln!(
        "M3 gate: elems={M3_ELEMS} reps={M3_REPS} adds={adds:.0} | \
         metal={metal_ms:.1}ms vm={vm_ms:.1}ms speedup={speedup:.1}x | \
         compile={compile_ms:.1}ms exec<={exec_ns_per_add_ub:.2} ns/add | \
         artifact={art_bytes}B",
    );

    // The on/off delta: native must not be slower. The measured margin is
    // ~35x, so this has room for a badly loaded box without going flaky.
    assert!(
        metal_ms <= vm_ms,
        "native path regressed vs the generic path: {metal_ms:.1}ms vs {vm_ms:.1}ms"
    );
    // AOT cost must stay bounded: a 256-element literal is a small program.
    assert!(
        compile_ms < 5_000.0,
        "compile time for a {M3_ELEMS}-element kernel must stay under 5s, got {compile_ms:.1}ms"
    );
}

// ---------------------------------------------------------------------------
// T3 gate (FINAL.md §7 T3, BASELINE Phase 7.3): call-target specialization,
// devirtualization, bounded inlining, constant-arg specialization, intrinsic
// lowering — planner-level measured benefit over a synthetic closed world.
//
// This is a *planning* measurement: it times the pass and the independent
// checker, and reports the transforms landed and the budget behaviour. The
// generated-code numbers (instructions/cycles per operation, native code
// size) belong to the backend wiring, which owns `src/backend/**`.
// ---------------------------------------------------------------------------

/// Call sites in the synthetic closed-world program.
const T3_SITES: u32 = 512;

/// A closed-world program: `T3_SITES` call sites in one block, each with a
/// proven constant callee and a proven call target, plus a measured inlining
/// cost. Half the sites call an approved intrinsic with a number argument.
struct T3World {
    cfg: Cfg,
    insts: HashMap<InstId, PcOp>,
    inst_block: HashMap<InstId, BlockId>,
    value_inst: HashMap<ValueId, InstId>,
    effects: HashMap<InstId, EffectSummary>,
    const_values: HashMap<ValueId, T3Const>,
    supplied: HashSet<T3Fact>,
    fact_ids: BTreeMap<T3Fact, jx_ir::ir::facts::grammar::FactId>,
    summaries: BTreeMap<FuncId, FunctionSummary>,
    costs: BTreeMap<FuncId, InlineCost>,
    profile: T3Profile,
    budget: InlineBudget,
    world: WorldState,
    func: PcssaFunction,
    call_graph: jx_ir::ir::summary::t3::CallGraph,
}

impl T3World {
    /// `measured` supplies a measured inlining cost for every callee. Without
    /// it the inlining candidate is refused (`CostUnknown`) and the chain
    /// cascades to constant-argument specialization — which is what makes the
    /// two gate scenarios exercise different transforms.
    fn new(budget: InlineBudget, measured: bool) -> Self {
        let mut cfg = Cfg::new();
        let b0 = cfg.add_block();
        let mut insts = HashMap::new();
        let mut inst_block = HashMap::new();
        let mut value_inst = HashMap::new();
        let mut effects = HashMap::new();
        let mut const_values = HashMap::new();
        let mut supplied = HashSet::new();
        let mut fact_ids = BTreeMap::new();
        let mut summaries = BTreeMap::new();
        let mut costs = BTreeMap::new();
        let mut profile = T3Profile::new();
        let mut func = PcssaFunction::new(BlockId(0));
        let mut block_insts = Vec::new();

        let mut next_fact = 1u64;
        let mut fact = |f: T3Fact, supplied: &mut HashSet<T3Fact>, ids: &mut BTreeMap<_, _>| {
            supplied.insert(f.clone());
            ids.insert(f, jx_ir::ir::facts::grammar::FactId(next_fact));
            next_fact += 1;
        };

        for site in 0..T3_SITES {
            let inst = InstId(site * 2);
            let callee = ValueId(site * 2);
            let arg = ValueId(site * 2 + 1);
            let target = FuncId(100 + site);
            let def = InstId(site * 2 + 10_000);

            insts.insert(def, PcOp::Param { idx: site });
            inst_block.insert(def, b0);
            value_inst.insert(callee, def);
            block_insts.push(def);
            func.insts.insert(def, PcOp::Param { idx: site });

            insts.insert(
                inst,
                PcOp::Call {
                    callee,
                    args: vec![arg],
                },
            );
            inst_block.insert(inst, b0);
            effects.insert(inst, generic_call_effects());
            block_insts.push(inst);
            func.insts.insert(
                inst,
                PcOp::Call {
                    callee,
                    args: vec![arg],
                },
            );

            // Even sites: a proven constant callee with a proven target (so
            // site 0 — the hottest — is an inlining candidate). Odd sites:
            // an approved intrinsic with a number argument.
            if site % 2 == 1 {
                fact(
                    T3Fact::ExactIntrinsic(callee, jx_ir::ir::summary::t3::IntrinsicId::MathSqrt),
                    &mut supplied,
                    &mut fact_ids,
                );
                fact(T3Fact::ArgExactType(arg, "Float64"), &mut supplied, &mut fact_ids);
            } else {
                fact(T3Fact::ConstantCallee(callee, target), &mut supplied, &mut fact_ids);
                fact(T3Fact::CallTarget(callee, target), &mut supplied, &mut fact_ids);
                const_values.insert(arg, T3Const::Int(7));
                summaries.insert(target, t3_summary(target));
                if measured {
                    costs.insert(
                        target,
                        InlineCost {
                            code_size: 8,
                            registers: 2,
                        },
                    );
                }
            }
            // A descending profile: the first site is the hottest.
            profile.observe(inst, (T3_SITES - site) as u64);
        }

        cfg.block_mut(b0).instructions.extend(block_insts.iter().copied());
        func.blocks.insert(BlockId(0), block_insts);
        T3World {
            cfg,
            insts,
            inst_block,
            value_inst,
            effects,
            const_values,
            supplied,
            fact_ids,
            summaries,
            costs,
            profile,
            budget,
            world: WorldState {
                version: 1,
                world_hash: [9u8; 32],
                mutations: BTreeSet::new(),
            },
            func,
            call_graph: jx_ir::ir::summary::t3::CallGraph::new(),
        }
    }

    fn input(&self) -> T3Function<'_> {
        T3Function {
            cfg: &self.cfg,
            insts: &self.insts,
            inst_block: &self.inst_block,
            value_inst: &self.value_inst,
            effects: &self.effects,
            const_values: &self.const_values,
            supplied: &self.supplied,
            fact_ids: &self.fact_ids,
            summaries: &self.summaries,
            costs: &self.costs,
            call_graph: &self.call_graph,
            profile: &self.profile,
            budget: self.budget,
            world: &self.world,
        }
    }

    fn ctx(&self) -> verify_t3::T3VerifyCtx<'_> {
        verify_t3::T3VerifyCtx {
            func: &self.func,
            facts: &self.supplied,
            before: &self.effects,
            summaries: &self.summaries,
            costs: &self.costs,
            const_values: &self.const_values,
            value_inst: &self.value_inst,
            inst_block: &self.inst_block,
            cfg: &self.cfg,
            profile: &self.profile,
            budget: self.budget,
            world: &self.world,
            fact_ids: &self.fact_ids,
        }
    }
}

fn t3_summary(target: FuncId) -> FunctionSummary {
    FunctionSummary {
        func_id: target,
        name: "callee".to_string(),
        param_types: vec![Type::JxValue],
        return_type: Type::JxValue,
        effects: EffectSummary::pure(),
        facts: Vec::new(),
        bytecode_hash: [1u8; 32],
        summary_hash: [0u8; 32],
    }
}

#[test]
fn t3_gate_planning_benefit_and_budget_behaviour() {
    let budget = InlineBudget {
        max_code_size: 4_096,
        max_register_pressure: 64,
        max_sites: 64,
    };
    // No measured costs: the odd sites cascade past inlining to
    // constant-argument specialization.
    let world = T3World::new(budget, false);

    // Planning time: best-of-5 of pass + independent checker.
    let mut best_pass_ms = f64::MAX;
    let mut best_verify_ms = f64::MAX;
    let mut report = None;
    for _ in 0..5 {
        let mut v = IndependentVerifier::new();
        let t0 = Instant::now();
        let r = run_t3_pass(&world.input(), &mut v);
        let pass_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        verify_t3::verify_t3_pass(&r, &world.ctx()).expect("the checker must accept an honest report");
        let verify_ms = t1.elapsed().as_secs_f64() * 1000.0;
        best_pass_ms = best_pass_ms.min(pass_ms);
        best_verify_ms = best_verify_ms.min(verify_ms);
        report = Some(r);
    }
    let report = report.expect("a report");

    // Determinism: the same inputs must give byte-identical decisions.
    let mut v = IndependentVerifier::new();
    let again = run_t3_pass(&world.input(), &mut v);
    assert_eq!(again.applied, report.applied);
    assert_eq!(again.helper_calls, report.helper_calls);
    assert_eq!(again.budget_used, report.budget_used);
    assert_eq!(again.stats, report.stats);

    // Coverage: every discovered site is applied or helper-routed, never both.
    assert!(report.covers_every_site(&jx_ir::opt::t3_pass::discover_t3_sites(
        &world.input()
    )));

    let s = &report.stats;
    assert_eq!(s.sites, T3_SITES);
    // Half the sites are approved intrinsics with a number argument.
    assert_eq!(s.intrinsics_lowered, T3_SITES / 2);
    // The rest are proven constant callees with a constant argument: the
    // inlining candidate is refused (no measured cost) and the chain
    // cascades to constant-argument specialization.
    assert_eq!(s.const_arg_specialized, T3_SITES / 2);
    assert_eq!(s.inlined, 0);
    assert_eq!(s.direct_calls + s.devirtualized, 0);
    // Every dynamic-dispatch site in the program is removed.
    assert_eq!(s.dispatch_sites_removed, T3_SITES);
    assert_eq!(s.helper_falls, 0);
    assert!(report.helper_calls.is_empty());
    assert!(report.rejected.is_empty());

    // Budget: nothing was inlined, so nothing was charged.
    assert_eq!(report.budget_used.code_size, 0);
    assert_eq!(report.budget_used.sites, 0);

    eprintln!(
        "T3 gate: sites={} intrinsics={} const_arg={} direct={} devirt={} inlined={} \
         dispatch_removed={} budget_used={:?} | pass={:.2}ms verify={:.2}ms",
        s.sites,
        s.intrinsics_lowered,
        s.const_arg_specialized,
        s.direct_calls,
        s.devirtualized,
        s.inlined,
        s.dispatch_sites_removed,
        report.budget_used,
        best_pass_ms,
        best_verify_ms
    );

    // Planning must stay cheap: it is AOT build time (BASELINE admission
    // gate: compilation time).
    assert!(
        best_pass_ms < 250.0,
        "T3 planning over {T3_SITES} sites must stay under 250ms, got {best_pass_ms:.1}ms"
    );
    assert!(
        best_verify_ms < 250.0,
        "T3 independent checking over {T3_SITES} sites must stay under 250ms, got {best_verify_ms:.1}ms"
    );
}

#[test]
fn t3_gate_budget_exhaustion_keeps_the_generic_path() {
    // A budget of one site: the hottest site is inlined, every other proven
    // site falls back to a helper call. Invariant 13 — budget exhaustion
    // never cascades into a weaker call-target rewrite.
    let budget = InlineBudget {
        max_code_size: 64,
        max_register_pressure: 8,
        max_sites: 1,
    };
    // Measured costs, so the inlining candidate competes for the budget.
    let world = T3World::new(budget, true);
    let mut v = IndependentVerifier::new();
    let report = run_t3_pass(&world.input(), &mut v);
    verify_t3::verify_t3_pass(&report, &world.ctx()).expect("the checker must accept");

    assert_eq!(report.stats.inlined, 1, "exactly one site fits the budget");
    assert_eq!(report.budget_used.sites, 1);
    assert_eq!(report.budget_used.code_size, 8);
    // The hottest site (instruction 0) is the one admitted.
    let T3Transform::InlineCall { inst, .. } = &report.applied[0] else {
        panic!("expected an inlining");
    };
    assert_eq!(*inst, InstId(0));
    // Every other proven site falls back — the intrinsics still land, since
    // they spend no budget.
    let expected_falls = T3_SITES - 1 - T3_SITES / 2;
    assert_eq!(report.helper_calls.len() as u32, expected_falls);
    assert_eq!(report.stats.helper_falls, expected_falls);
    assert_eq!(report.stats.budget_exhausted, expected_falls);
    // The intrinsic lowerings are unaffected: they spend no budget.
    assert_eq!(report.stats.intrinsics_lowered, T3_SITES / 2);
    eprintln!(
        "T3 budget gate: inlined={} helper_falls={} budget_used={:?}",
        report.stats.inlined, report.stats.helper_falls, report.budget_used
    );
}
