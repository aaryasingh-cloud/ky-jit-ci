//! Cranelift backend, shape 4 of 4: **f64loop** — the M3-gate kernel.
//!
//! `sum(a: f64*, n: i64) -> f64 { s = 0; for (i = 0; i < n; i++) s += a[i]; }`
//! built directly in JX-MSSA (raw f64 load via GEP under the proven-in-bounds
//! contract), lowered to Cranelift IR, optimized, emitted to an object,
//! linked, W^X installed and called through the C ABI.
//!
//! This is the shape the M3 gate measures, so it carries the C5 numeric
//! contract: results are checked **bit-exactly** against a plain Rust
//! reference loop over the same buffer, including signed zero, NaN payloads
//! and `inf + (-inf)`.
//!
//! The second half pins C4 state reconciliation on this backend: a safepoint
//! on the loop back edge with a live GC ref must produce a machine map that
//! covers it, and the packager-facing stack map must carry the ref in a
//! machine slot.
//!
//! Feature-gated on `cranelift-backend`.

#![cfg(feature = "cranelift-backend")]

mod cranelift_common;

use cranelift_common::Compiled;
use jx_ir::artifact::cache::ArtifactCache;
use jx_ir::artifact::format::{NativeVariant, StackMap, TargetFeatures, UnwindInfo};
use jx_ir::artifact::install::install_native_variant;
use jx_ir::backend::cranelift::emit::link_text_image;
use jx_ir::backend::cranelift::pipeline::{CraneliftOptLevel, CraneliftPipeline};
use jx_ir::backend::cranelift::CraneliftBuilder;
use jx_ir::backend::mssa::{
    CmpOp, ConstImm, MBlockId, MInstId, MOp, MType, MValueId, MssaFunction,
};
use jx_ir::ir::pcssa::ids::EdgeId;
use std::collections::{BTreeMap, HashMap};

/// Build the MSSA for the f64 sum loop. Block layout:
///   b0 entry:  consts; jump b1
///   b1 header: phi_i, phi_sum, icmp, br b2/b3
///   b2 body:   gep, load, fadd, add, jump b1
///   b3 exit:   ret phi_sum
fn sum_loop_mssa() -> MssaFunction {
    let mut f = MssaFunction::new(MType::F64);
    f.params.push((MValueId(0), MType::Ptr)); // a: f64*
    f.params.push((MValueId(1), MType::I64)); // n
    let b0 = f.entry;
    let b1 = f.add_block();
    let b2 = f.add_block();
    let b3 = f.add_block();

    // b0: i = 0, sum = 0.0, one = 1; jump header
    f.add_inst_at(b0, MInstId(100), MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    f.add_inst_at(b0, MInstId(101), MOp::Const { ty: MType::F64, imm: ConstImm::Float(0.0f64.to_bits()) }, MType::F64);
    f.add_inst_at(b0, MInstId(102), MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    f.add_inst_at(b0, MInstId(103), MOp::Jump { target: b1 }, MType::Void);

    // b1: phis (must be first in the block), icmp, br
    let mut ops_i = BTreeMap::new();
    ops_i.insert(EdgeId(0), (b0, MValueId(100)));
    ops_i.insert(EdgeId(1), (b2, MValueId(111))); // i2 from body
    f.add_inst_at(b1, MInstId(104), MOp::Phi { block: b1, operands: ops_i }, MType::I64);
    let mut ops_sum = BTreeMap::new();
    ops_sum.insert(EdgeId(0), (b0, MValueId(101)));
    ops_sum.insert(EdgeId(1), (b2, MValueId(110))); // sum2 from body
    f.add_inst_at(b1, MInstId(105), MOp::Phi { block: b1, operands: ops_sum }, MType::F64);
    f.add_inst_at(b1, MInstId(106), MOp::ICmp { op: CmpOp::Lt, ty: MType::I64, a: MValueId(104), b: MValueId(1) }, MType::I8);
    f.add_inst_at(b1, MInstId(107), MOp::Br { cond: MValueId(106), then: b2, els: b3 }, MType::Void);

    // b2: gep a[i]; v = load; sum2 = sum + v; i2 = i + 1; jump header
    f.add_inst_at(b2, MInstId(108), MOp::Gep { ty: MType::F64, base: MValueId(0), index: MValueId(104) }, MType::Ptr);
    f.add_inst_at(b2, MInstId(109), MOp::Load { ty: MType::F64, addr: MValueId(108), offset: 0 }, MType::F64);
    f.add_inst_at(b2, MInstId(110), MOp::FAdd { ty: MType::F64, a: MValueId(105), b: MValueId(109) }, MType::F64);
    f.add_inst_at(b2, MInstId(111), MOp::Add { ty: MType::I64, a: MValueId(104), b: MValueId(102) }, MType::I64);
    f.add_inst_at(b2, MInstId(112), MOp::Jump { target: b1 }, MType::Void);

    // b3: return sum
    f.add_inst_at(b3, MInstId(113), MOp::Ret { val: Some(MValueId(105)) }, MType::Void);

    f
}

/// Same sum loop, but with a safepoint on the loop backedge (block b2, before
/// the jump) and a GC-ref-marked live value, so the builder captures a
/// machine map and the C4 coverage verifier has something to check.
fn sum_loop_with_safepoint() -> MssaFunction {
    let mut f = sum_loop_mssa();
    let b2 = MBlockId(2);
    f.add_inst_at(b2, MInstId(114), MOp::Safepoint { id: 1 }, MType::Void);
    // Reorder block b2 so the Jump follows the safepoint.
    let ids = f.blocks.get_mut(&b2).unwrap();
    let jump_pos = ids.iter().position(|&i| i == MInstId(112)).unwrap();
    let sp_pos = ids.iter().position(|&i| i == MInstId(114)).unwrap();
    ids.swap(jump_pos, sp_pos);
    f.safepoints.push(jx_ir::backend::mssa::Safepoint {
        inst_id: jx_ir::ir::pcssa::ids::InstId(114),
        live_gc_refs: vec![jx_ir::ir::pcssa::ids::ValueId(0)],
        live_values: vec![(
            jx_ir::ir::pcssa::ids::ValueId(0),
            jx_ir::backend::mssa::MachineLoc::reg(jx_ir::backend::mssa::RegClass::Gpr),
        )],
    });
    f
}

fn compile_loop() -> Compiled {
    cranelift_common::compile(&sum_loop_mssa(), CraneliftOptLevel::Aggressive).expect("compile f64loop")
}

fn native_sum(buf: &[f64]) -> f64 {
    let c = compile_loop();
    let entry = unsafe { c.entry_ptr() };
    let f: extern "C" fn(*const f64, i64) -> f64 = unsafe { std::mem::transmute(entry) };
    let r = f(buf.as_ptr(), buf.len() as i64);
    drop(c);
    r
}

fn reference_sum(buf: &[f64]) -> f64 {
    buf.iter().fold(0.0f64, |a, b| a + b)
}

#[test]
fn f64_loop_matches_reference() {
    let buf: Vec<f64> = (0..1000).map(|i| (i as f64) * 0.5 - 250.0).collect();
    let native = native_sum(&buf);
    let reference = reference_sum(&buf);
    assert_eq!(
        native.to_bits(),
        reference.to_bits(),
        "native f64 sum must match reference bit-exactly"
    );
}

#[test]
fn f64_loop_runtime_data_is_bit_exact_including_nan_payloads() {
    // C5: the runtime-data path (a real buffer, real `addsd` instructions) is
    // bit-exact against the Rust reference including NaN payloads. Unlike the
    // LLVM path there is no constant-folding divergence to pin here, but the
    // contract is the same: the hardware result is the answer.
    for buf in [
        vec![f64::INFINITY, -f64::INFINITY, 1.0],
        vec![f64::INFINITY, -f64::INFINITY],
        vec![-f64::INFINITY, f64::INFINITY, f64::INFINITY, -f64::INFINITY],
        vec![f64::NAN, 1.0, f64::INFINITY, -f64::INFINITY],
        vec![f64::from_bits(0x7ff8_0000_0000_0001), f64::INFINITY, -f64::INFINITY],
    ] {
        assert_eq!(
            native_sum(&buf).to_bits(),
            reference_sum(&buf).to_bits(),
            "runtime-data sum must be bit-exact (NaN payload included) for {buf:?}"
        );
    }
}

#[test]
fn f64_loop_empty_and_small() {
    assert_eq!(native_sum(&[]).to_bits(), 0.0f64.to_bits(), "n=0 must return +0.0");
    let buf = [3.5f64];
    assert_eq!(native_sum(&buf).to_bits(), 3.5f64.to_bits());
    let buf = [1.0, -1.0];
    assert_eq!(native_sum(&buf).to_bits(), 0.0f64.to_bits(), "1 + -1 must be +0.0, not -0.0");
}

#[test]
fn f64_loop_nan_propagates() {
    let buf = [1.0, f64::NAN, 2.0];
    let r = native_sum(&buf);
    assert!(r.is_nan(), "NaN element must propagate through the native loop, got {r}");
}

#[test]
fn f64_loop_large() {
    let n = 100_000usize;
    let buf: Vec<f64> = (0..n).map(|i| (i as f64) / 7.0).collect();
    let native = native_sum(&buf);
    let reference = reference_sum(&buf);
    assert_eq!(native.to_bits(), reference.to_bits());
}

#[test]
fn f64_loop_compile_latency_is_low() {
    // The M3 gate measures compilation time as an admission metric. Cranelift's
    // selling point is latency: a single loop kernel must build, verify,
    // compile and link far faster than a debug-build LLVM pipeline would.
    // The bound is a regression guard, not a benchmark.
    let c = compile_loop();
    assert!(
        c.compile_secs < 5.0,
        "f64loop compile took {:.3}s — latency regression?",
        c.compile_secs
    );
    assert!(c.code_bytes > 0, "the loop body must have emitted code");
}

// ---------------------------------------------------------------------------
// C4: logical + final machine maps on the native path.
// ---------------------------------------------------------------------------

#[test]
fn c4_machine_map_coverage_and_execution() {
    let mssa = sum_loop_with_safepoint();

    // 1. Lower MSSA → Cranelift IR.
    let mut builder = CraneliftBuilder::new("jx_cl_f64loop_c4");
    builder.build_function(&mssa).expect("IR build");

    // 2. Admission: the Cranelift verifier is the backend's own structural
    //    check and runs on every function of the image.
    let pipeline = CraneliftPipeline::new(CraneliftOptLevel::Aggressive).expect("pipeline");
    let isa = pipeline.isa().expect("host ISA");
    builder.verify_with(&*isa).expect("cranelift verifier");

    // 3. C4: every value live at the safepoint must have a machine location.
    builder
        .verify_machine_map_coverage(&mssa)
        .expect("C4 coverage must pass");
    assert_eq!(builder.safepoint_maps().len(), 1, "one safepoint → one machine map");
    let map = &builder.safepoint_maps()[0];
    assert!(
        map.entries.len() >= 4,
        "map covers params + loop values, got {}",
        map.entries.len()
    );

    // 4. The packager-facing stack maps carry the GC ref in a machine slot.
    let maps = builder.native_stack_maps(&mssa);
    assert_eq!(maps.len(), 1);
    assert_eq!(
        maps[0].live_gc_refs.len(),
        1,
        "the f64* base is a live GC ref at the backedge safepoint"
    );

    // 5. Emit, link, install and run — the safepoint must not change results.
    let emitter = jx_ir::backend::cranelift::emit::CraneliftEmitter::new(isa, "jx_cl_f64loop_c4")
        .expect("emitter");
    let symbol = builder.entry_symbol().to_string();
    let obj = emitter.compile(&builder, &mssa).expect("emit");
    let linked = link_text_image(&obj.code, &symbol).expect("link");
    let relocs = linked.externals.clone();
    let text = linked.image;
    let off = linked.entry;

    // Append a no-op stub (xor eax,eax; ret) INSIDE the image so the rel32
    // call can reach it (the host binary is >2GB away from the mmap).
    let stub_off = text.len();
    let mut text = text;
    text.extend_from_slice(&[0x31, 0xc0, 0xc3]); // xor eax,eax; ret

    let variant = NativeVariant {
        func_id: 78,
        bytecode_hash: [0u8; 32],
        summary_hashes: vec![],
        target_features: TargetFeatures {
            arch: "x86_64".into(),
            features: CraneliftPipeline::isa_features(&*pipeline.isa().expect("isa")),
        },
        abi_fingerprint: [0u8; 32],
        code: text,
        relocations: vec![],
        stack_maps: Vec::<StackMap>::new(),
        unwind_info: UnwindInfo {
            func_id: 78,
            frame_size: 0,
            spill_map: HashMap::new(),
            gc_ref_offsets: vec![],
            continuation_links: vec![],
        },
    };
    let dir = std::env::temp_dir().join(format!("jx-cl-f64loop-c4-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cache = ArtifactCache::new(dir).unwrap();
    let installed = install_native_variant(&variant, &cache).unwrap();
    assert_eq!(installed.unwind_info.func_id, 78);

    // Patch the `call jx_safepoint` sites to the in-region no-op stub (the
    // real GC poll is provided by the host at integration time).
    let page = 4096usize;
    let base = (installed.code_ptr as usize) & !(page - 1);
    let size = ((installed.code_ptr as usize + installed.code_size + page - 1) & !(page - 1)) - base;
    unsafe {
        libc::mprotect(
            base as *mut libc::c_void,
            size,
            libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
        );
    }
    let mut patched = 0usize;
    for r in &relocs {
        if r.symbol == "jx_safepoint" {
            let site = unsafe { installed.code_ptr.add(r.offset as usize) };
            // rel32 = stub - (site + 4); the site is the rel32 displacement.
            let disp = (stub_off as i64) - ((r.offset as i64) + 4);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    disp.to_le_bytes().as_ptr(),
                    site as *mut u8,
                    4,
                );
            }
            patched += 1;
        }
    }
    assert!(patched >= 1, "the safepoint call must be a recorded external relocation");
    unsafe {
        libc::mprotect(base as *mut libc::c_void, size, libc::PROT_READ | libc::PROT_EXEC);
    }

    // Execution through the full pipeline must be unchanged by the safepoint.
    let entry = unsafe { installed.code_ptr.add(off as usize) };
    let f: extern "C" fn(*const f64, i64) -> f64 = unsafe { std::mem::transmute(entry) };
    let buf: Vec<f64> = (0..500).map(|i| (i as f64) * 1.25 - 100.0).collect();
    assert_eq!(
        f(buf.as_ptr(), buf.len() as i64).to_bits(),
        reference_sum(&buf).to_bits(),
        "safepoint must not perturb the loop result"
    );
}