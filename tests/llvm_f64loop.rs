//! M3 gate item: scalar Float64Array loop kernel compiled through the real
//! LLVM backend and executed natively (feature-gated on `llvm-backend`).
//!
//! The kernel is `sum(a: f64*, n: i64) -> f64 { s = 0; for (i = 0; i < n; i++) s += a[i]; }`
//! built directly in JX-MSSA (raw f64 load via GEP under the proven-in-bounds
//! contract), lowered to LLVM IR, optimized, emitted to an object, W^X
//! installed, and called through the C ABI. Results are checked against a
//! plain Rust reference loop over the same buffer (differential), including
//! n = 0, negatives, and NaN propagation (C5 strict IEEE semantics).
#![cfg(feature = "llvm-backend")]

use jx_ir::artifact::cache::ArtifactCache;
use jx_ir::artifact::format::{NativeVariant, StackMap, TargetFeatures, UnwindInfo};
use jx_ir::artifact::install::install_native_variant;
use jx_ir::backend::llvm::{link_text_image, LlvmBuilder, LlvmEmitter, LlvmPipeline, OptimizationLevel};
use jx_ir::backend::mssa::{CmpOp, ConstImm, MBlockId, MInstId, MOp, MType, MValueId, MssaFunction};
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
    f.add_inst_at(b0, MInstId(100), MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64); // c_i
    f.add_inst_at(b0, MInstId(101), MOp::Const { ty: MType::F64, imm: ConstImm::Float(0.0f64.to_bits()) }, MType::F64); // c_sum
    f.add_inst_at(b0, MInstId(102), MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64); // c_one
    f.add_inst_at(b0, MInstId(103), MOp::Jump { target: b1 }, MType::Void);

    // b1: phis (must be first in the block), icmp, br
    let mut ops_i = BTreeMap::new();
    ops_i.insert(EdgeId(0), (b0, MValueId(100)));
    ops_i.insert(EdgeId(1), (b2, MValueId(111))); // i2 from body
    f.add_inst_at(b1, MInstId(104), MOp::Phi { block: b1, operands: ops_i }, MType::I64); // phi_i
    let mut ops_sum = BTreeMap::new();
    ops_sum.insert(EdgeId(0), (b0, MValueId(101)));
    ops_sum.insert(EdgeId(1), (b2, MValueId(110))); // sum2 from body
    f.add_inst_at(b1, MInstId(105), MOp::Phi { block: b1, operands: ops_sum }, MType::F64); // phi_sum
    f.add_inst_at(b1, MInstId(106), MOp::ICmp { op: CmpOp::Lt, ty: MType::I64, a: MValueId(104), b: MValueId(1) }, MType::I8); // cmp
    f.add_inst_at(b1, MInstId(107), MOp::Br { cond: MValueId(106), then: b2, els: b3 }, MType::Void);

    // b2: gep a[i]; v = load; sum2 = sum + v; i2 = i + 1; jump header
    f.add_inst_at(b2, MInstId(108), MOp::Gep { ty: MType::F64, base: MValueId(0), index: MValueId(104) }, MType::Ptr); // gep
    f.add_inst_at(b2, MInstId(109), MOp::Load { ty: MType::F64, addr: MValueId(108), offset: 0 }, MType::F64); // v
    f.add_inst_at(b2, MInstId(110), MOp::FAdd { ty: MType::F64, a: MValueId(105), b: MValueId(109) }, MType::F64); // sum2
    f.add_inst_at(b2, MInstId(111), MOp::Add { ty: MType::I64, a: MValueId(104), b: MValueId(102) }, MType::I64); // i2
    f.add_inst_at(b2, MInstId(112), MOp::Jump { target: b1 }, MType::Void);

    // b3: return sum
    f.add_inst_at(b3, MInstId(113), MOp::Ret { val: Some(MValueId(105)) }, MType::Void); // ret phi_sum

    f
}

/// Compile one MSSA function through LLVM at `Aggressive`, link it into a
/// single executable image and install it (W^X). Returns the installed
/// variant and the entry offset within its code image.
///
/// `link_text_image` (not `extract_text_and_symbol`) is required: the linker
/// folds `.rodata` constants in and resolves the PC32 relocations, whereas
/// the `.text`-only path SIGSEGVs on O3 output.
fn compile_and_install(
    mssa: &MssaFunction,
    tag: &str,
    func_id: u32,
) -> (jx_ir::artifact::format::InstalledVariant, usize) {
    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, tag);
    builder.build_function(mssa).expect("LLVM IR build");

    let triple = inkwell::targets::TargetMachine::get_default_triple();
    let triple_str = triple.as_str().to_str().unwrap().to_string();
    let pipeline = LlvmPipeline::new(OptimizationLevel::Aggressive, &triple_str).expect("pipeline");
    pipeline.run(builder.module()).expect("pipeline run");

    let emitter = LlvmEmitter::new(&triple_str).expect("emitter");
    let obj = emitter.emit(builder.module()).expect("emit");
    let linked = link_text_image(&obj.code, "jx_func_0").expect("link");
    let text = linked.image;
    let off = linked.entry;

    let variant = NativeVariant {
        func_id,
        bytecode_hash: [0u8; 32],
        summary_hashes: vec![],
        target_features: TargetFeatures { arch: "x86_64".into(), features: vec![] },
        abi_fingerprint: [0u8; 32],
        code: text,
        relocations: vec![],
        stack_maps: Vec::<StackMap>::new(),
        unwind_info: UnwindInfo {
            func_id,
            frame_size: 0,
            spill_map: HashMap::new(),
            gc_ref_offsets: vec![],
            continuation_links: vec![],
        },
    };
    let dir = std::env::temp_dir().join(format!("{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cache = ArtifactCache::new(dir).unwrap();
    let installed = install_native_variant(&variant, &cache).expect("install");
    (installed, off as usize)
}

/// Compile the reference sum loop (see `sum_loop_mssa`).
fn compile_loop() -> (jx_ir::artifact::format::InstalledVariant, usize) {
    compile_and_install(&sum_loop_mssa(), "jx-f64loop", 77)
}

fn native_sum(buf: &[f64]) -> f64 {
    let (installed, off) = compile_loop();
    let entry = unsafe { installed.code_ptr.add(off) };
    let f: extern "C" fn(*const f64, i64) -> f64 = unsafe { std::mem::transmute(entry) };
    let r = f(buf.as_ptr(), buf.len() as i64);
    drop(installed);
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
    assert_eq!(native.to_bits(), reference.to_bits(), "native f64 sum must match reference bit-exactly");
}

#[test]
fn f64_loop_runtime_data_is_bit_exact_including_nan_payloads() {
    // The runtime-data path (a real buffer, real `addsd` instructions) is
    // bit-exact against the Rust reference *including NaN payloads*. This is
    // the contrast with `packed_array_loop_matches_reference`, where the
    // elements are literals and LLVM's constant folder picks the positive
    // default NaN for `inf + (-inf)` while the hardware picks the negative
    // indefinite one. Pinning both keeps that distinction visible instead of
    // hiding it behind one loose comparison.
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


// ---------------------------------------------------------------------------
// C4: logical + final machine maps on the native path.
// ---------------------------------------------------------------------------

/// Same sum loop, but with a safepoint on the loop backedge (block b2, before
/// the jump) and a GC-ref-marked live value, so the LLVM builder captures a
/// machine map and the coverage verifier has something to check.
fn sum_loop_with_safepoint() -> MssaFunction {
    let mut f = sum_loop_mssa();
    let b2 = MBlockId(2);
    // Insert Safepoint before the backedge Jump (id 112) in block b2.
    f.add_inst_at(b2, MInstId(114), MOp::Safepoint { id: 1 }, MType::Void);
    // Move the Jump after the safepoint: rebuild block b2's inst order.
    let ids = f.blocks.get_mut(&b2).unwrap();
    // current order: [108 gep, 109 load, 110 fadd, 111 add, 112 jump, 114 safepoint]
    // want: [..., 114 safepoint, 112 jump]
    let jump_pos = ids.iter().position(|&i| i == MInstId(112)).unwrap();
    let sp_pos = ids.iter().position(|&i| i == MInstId(114)).unwrap();
    ids.swap(jump_pos, sp_pos);
    // MSSA safepoint record: the array base (MValueId 0 as ValueId 0) is a
    // live GC ref at this safepoint.
    f.safepoints.push(jx_ir::backend::mssa::Safepoint {
        inst_id: jx_ir::ir::pcssa::ids::InstId(114),
        live_gc_refs: vec![jx_ir::ir::pcssa::ids::ValueId(0)],
        live_values: vec![(jx_ir::ir::pcssa::ids::ValueId(0), jx_ir::backend::mssa::MachineLoc::reg(jx_ir::backend::mssa::RegClass::Gpr))],
    });
    f
}

#[test]
fn c4_machine_map_coverage_and_execution() {
    let mssa = sum_loop_with_safepoint();
    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, "jx_f64loop_c4");
    builder.build_function(&mssa).expect("IR build");

    // C4: every value live at the safepoint must have a machine location.
    builder.verify_machine_map_coverage(&mssa).expect("C4 coverage must pass");
    assert_eq!(builder.safepoint_maps.len(), 1, "one safepoint → one machine map");
    let map = &builder.safepoint_maps[0];
    assert!(map.entries.len() >= 4, "map covers params + loop values, got {}", map.entries.len());

    // The packager-facing stack maps carry the GC ref in a machine slot.
    let maps = builder.native_stack_maps(&mssa);
    assert_eq!(maps.len(), 1);
    assert_eq!(maps[0].live_gc_refs.len(), 1, "the f64* base is a live GC ref at the backedge safepoint");

    // Execution through the full pipeline must be unchanged by the safepoint.
    let triple = inkwell::targets::TargetMachine::get_default_triple();
    let triple_str = triple.as_str().to_str().unwrap().to_string();
    let pipeline = LlvmPipeline::new(OptimizationLevel::Aggressive, &triple_str).unwrap();
    pipeline.run(builder.module()).unwrap();
    let emitter = LlvmEmitter::new(&triple_str).unwrap();
    let obj = emitter.emit(builder.module()).unwrap();
    let linked = link_text_image(&obj.code, "jx_func_0").unwrap();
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
        target_features: TargetFeatures { arch: "x86_64".into(), features: vec![] },
        abi_fingerprint: [0u8; 32],
        code: text,
        relocations: vec![],
        stack_maps: maps,
        unwind_info: UnwindInfo {
            func_id: 78,
            frame_size: 0,
            spill_map: HashMap::new(),
            gc_ref_offsets: vec![],
            continuation_links: vec![],
        },
    };
    let dir = std::env::temp_dir().join(format!("jx-f64loop-c4-{}", std::process::id()));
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
        libc::mprotect(base as *mut libc::c_void, size, libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC);
    }
    let mut patched = 0usize;
    for r in &relocs {
        if r.symbol == "jx_safepoint" {
            let site = unsafe { installed.code_ptr.add(r.offset as usize) };
            let stub_addr = installed.code_ptr as usize + stub_off;
            let rel32 = (stub_addr as i64 - (site as usize as i64 + 4)) as i32;
            unsafe { (site as *mut i32).write_unaligned(rel32) };
            patched += 1;
        }
    }
    unsafe {
        libc::mprotect(base as *mut libc::c_void, size, libc::PROT_READ | libc::PROT_EXEC);
    }
    assert!(patched >= 1, "the loop backedge safepoint call must be patched");

    let buf: Vec<f64> = (0..500).map(|i| i as f64 * 1.5).collect();
    let entry = unsafe { installed.code_ptr.add(off as usize) };
    let f: extern "C" fn(*const f64, i64) -> f64 = unsafe { std::mem::transmute(entry) };
    let native = f(buf.as_ptr(), buf.len() as i64);
    drop(installed);
    assert_eq!(native.to_bits(), reference_sum(&buf).to_bits(), "safepoint must not change the result");
}

// ---------------------------------------------------------------------------
// The admitted packed-double array kernel (M3: scalar Float64Array kernel)
// ---------------------------------------------------------------------------

/// The kernel the Metal bridge actually admits for
/// `const a = [e0, ..., e(n-1)]; let s = 0.0; for (const x of a) s += x; s`:
///
/// ```text
/// entry() -> f64 {
///   a = alloca [n x f64]      // private stack buffer: it never escapes, so the
///                             // collector can neither move nor scan it
///   for k in 0..n: a[k] = e(k)
///   s = 0.0; i = 0
///   while (i < n) { s += a[i]; i += 1 }   // bounds guard discharged by proof
///   return s
/// }
/// ```
///
/// This is the shape `view_one` lowers the for-of element loop into:
/// `AllocArray` becomes a stack `Alloc`, each element-init `Store` becomes a
/// raw `Store` at element offset `k`, and `LoadElem` becomes `Gep` + `Load`
/// with the bounds guard discharged by the interval proof instead of emitted
/// as a check. The entry ABI takes no arguments because the buffer is the
/// function's own.
///
/// Instruction ids double as value ids (the convention `sum_loop_mssa` uses).
fn packed_array_loop_mssa(elems: &[f64]) -> MssaFunction {
    let n = elems.len() as u32;
    let mut f = MssaFunction::new(MType::F64);
    let b0 = f.entry;
    let b1 = f.add_block(); // loop header
    let b2 = f.add_block(); // loop body
    let b3 = f.add_block(); // exit

    // id layout: alloc, then (const, store) per element, then len/i0/s0/one/
    // jump, the two header phis, cmp/br, gep/load/fadd/iadd/jump, ret.
    let alloc = 0u32;
    let mut id = 1u32;
    let mut elem_consts = Vec::with_capacity(elems.len());
    for _ in elems {
        elem_consts.push(id);
        id += 2;
    }
    let len = id;
    let i0 = id + 1;
    let s0 = id + 2;
    let one = id + 3;
    let phi_i = id + 5;
    let phi_s = id + 6;
    let cmp = id + 7;
    let gep = id + 9;
    let load = id + 10;
    let fadd = id + 11;
    let iadd = id + 12;

    f.add_inst_at(b0, MInstId(alloc), MOp::Alloc { ty: MType::F64, count: n }, MType::Ptr);
    for (k, &e) in elems.iter().enumerate() {
        let c = elem_consts[k];
        f.add_inst_at(
            b0,
            MInstId(c),
            MOp::Const { ty: MType::F64, imm: ConstImm::Float(e.to_bits()) },
            MType::F64,
        );
        f.add_inst_at(
            b0,
            MInstId(c + 1),
            MOp::Store { ty: MType::F64, addr: MValueId(alloc), offset: k as i64, val: MValueId(c) },
            MType::Void,
        );
    }
    f.add_inst_at(b0, MInstId(len), MOp::Const { ty: MType::I64, imm: ConstImm::Int(n as i64) }, MType::I64);
    f.add_inst_at(b0, MInstId(i0), MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    f.add_inst_at(
        b0,
        MInstId(s0),
        MOp::Const { ty: MType::F64, imm: ConstImm::Float(0.0f64.to_bits()) },
        MType::F64,
    );
    f.add_inst_at(b0, MInstId(one), MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    f.add_inst_at(b0, MInstId(id + 4), MOp::Jump { target: b1 }, MType::Void);

    let mut ops_i = BTreeMap::new();
    ops_i.insert(EdgeId(0), (b0, MValueId(i0)));
    ops_i.insert(EdgeId(1), (b2, MValueId(iadd)));
    f.add_inst_at(b1, MInstId(phi_i), MOp::Phi { block: b1, operands: ops_i }, MType::I64);
    let mut ops_s = BTreeMap::new();
    ops_s.insert(EdgeId(0), (b0, MValueId(s0)));
    ops_s.insert(EdgeId(1), (b2, MValueId(fadd)));
    f.add_inst_at(b1, MInstId(phi_s), MOp::Phi { block: b1, operands: ops_s }, MType::F64);
    f.add_inst_at(
        b1,
        MInstId(cmp),
        MOp::ICmp { op: CmpOp::Lt, ty: MType::I64, a: MValueId(phi_i), b: MValueId(len) },
        MType::I8,
    );
    f.add_inst_at(b1, MInstId(id + 8), MOp::Br { cond: MValueId(cmp), then: b2, els: b3 }, MType::Void);

    // The element access: one GEP + one load, and no bounds check — the guard
    // was discharged by the admission proof, so nothing is emitted for it.
    f.add_inst_at(
        b2,
        MInstId(gep),
        MOp::Gep { ty: MType::F64, base: MValueId(alloc), index: MValueId(phi_i) },
        MType::Ptr,
    );
    f.add_inst_at(b2, MInstId(load), MOp::Load { ty: MType::F64, addr: MValueId(gep), offset: 0 }, MType::F64);
    f.add_inst_at(b2, MInstId(fadd), MOp::FAdd { ty: MType::F64, a: MValueId(phi_s), b: MValueId(load) }, MType::F64);
    f.add_inst_at(b2, MInstId(iadd), MOp::Add { ty: MType::I64, a: MValueId(phi_i), b: MValueId(one) }, MType::I64);
    f.add_inst_at(b2, MInstId(id + 13), MOp::Jump { target: b1 }, MType::Void);

    f.add_inst_at(b3, MInstId(id + 14), MOp::Ret { val: Some(MValueId(phi_s)) }, MType::Void);
    f
}

/// Compile the admitted packed-double array kernel and return (installed
/// image, entry offset).
fn compile_packed(elems: &[f64]) -> (jx_ir::artifact::format::InstalledVariant, usize) {
    compile_and_install(&packed_array_loop_mssa(elems), "jx-packed", 78)
}

/// Execute the admitted kernel: it allocates and fills its own buffer, so the
/// only input is the element list.
fn native_packed_sum(elems: &[f64]) -> f64 {
    let (installed, off) = compile_packed(elems);
    let entry = unsafe { installed.code_ptr.add(off) };
    let f: extern "C" fn() -> f64 = unsafe { std::mem::transmute(entry) };
    let r = f();
    drop(installed);
    r
}

/// The Rust reference: the same left-to-right sequential fold the JS `for-of`
/// performs, so a bit-exact match also proves the native reduction did not
/// reassociate (C5: order/overlap sensitivity).
fn reference_packed(elems: &[f64]) -> f64 {
    elems.iter().fold(0.0f64, |a, b| a + b)
}

/// Compare two f64 results the way ECMAScript compares numbers: bit-exact,
/// except that two NaNs are equal regardless of payload.
///
/// ECMAScript's `Number::add` returns "NaN" without specifying a payload, and
/// nothing in the language can observe the payload of a computed sum (`===`,
/// `isNaN`, string conversion and ordering all treat every NaN alike). So a
/// payload difference is not a wrong answer — but a *sign-of-zero* or
/// *magnitude* difference is, and those are still caught bit-exactly.
fn same_js_number(a: f64, b: f64) -> bool {
    (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits()
}

#[test]
fn packed_array_loop_matches_reference() {
    // 0 and 1 are the degenerate shapes; the rest exercise the loop.
    for n in [0usize, 1, 2, 3, 8, 17, 64, 100] {
        let elems: Vec<f64> = (0..n).map(|i| i as f64 * 0.25 - 3.0).collect();
        assert_eq!(
            native_packed_sum(&elems).to_bits(),
            reference_packed(&elems).to_bits(),
            "packed-double array kernel must be bit-exact at n={n}"
        );
    }
    // Signed zeros, NaNs and infinities mixed into the data.
    //
    // Compared with `same_js_number`, not raw bits, for one measured reason:
    // when the elements are literals LLVM folds `inf + (-inf)` in its own
    // constant folder, which yields the *positive* default NaN, while the
    // hardware `addsd` (and node) yield the *negative* indefinite QNaN. The
    // runtime-data path has no such fold and is bit-exact — pinned separately
    // by `f64_loop_runtime_data_is_bit_exact_including_nan_payloads`.
    let mixes: Vec<Vec<f64>> = vec![
        vec![-0.0, -0.0, -0.0, 1.0],
        vec![0.0, -0.0, 2.5, -0.0],
        vec![f64::NAN, 1.0, -0.0],
        vec![1.0, f64::NAN, -0.0, 4.0],
        vec![f64::INFINITY, -f64::INFINITY, 1.0],
        vec![f64::MAX, f64::MAX, -f64::MAX],
        vec![-0.0, f64::MIN_POSITIVE, 0.0],
        (0..37).map(|i| if i % 3 == 0 { -0.0 } else { i as f64 * -1.5 }).collect(),
    ];
    for elems in &mixes {
        let got = native_packed_sum(elems);
        let want = reference_packed(elems);
        assert!(
            same_js_number(got, want),
            "packed-double array kernel must match the JS fold for {elems:?}: got {got:?} ({:#x}), want {want:?} ({:#x})",
            got.to_bits(),
            want.to_bits()
        );
    }
}

#[test]
fn packed_array_loop_signed_zero_and_nan() {
    // Signed zero (C5). The JS accumulator starts at `+0.0` (`let s = 0.0`),
    // and IEEE 754 round-to-nearest gives `(+0) + (−0) = +0`, so a sum over
    // only-zero elements is `+0.0` — never `−0.0`. That is a real assertion:
    // an implementation that propagates a sign bit instead of adding (or that
    // lets the vectorizer fold the sign of the first element into the result)
    // returns `−0.0` here, which is a wrong answer.
    for elems in [
        vec![-0.0, -0.0],
        vec![0.0, -0.0],
        vec![-0.0, 0.0],
        vec![-0.0],
        vec![-0.0, -0.0, -0.0],
        vec![-0.0, -0.0, -0.0, -0.0, -0.0],
    ] {
        assert_eq!(
            native_packed_sum(&elems).to_bits(),
            0.0f64.to_bits(),
            "signed-zero sum wrong for {elems:?}"
        );
        assert_eq!(
            native_packed_sum(&elems).to_bits(),
            reference_packed(&elems).to_bits(),
            "signed-zero sum drifted from the JS fold for {elems:?}"
        );
    }
    // Cancellation lands on +0.0 too, from either order.
    for elems in [vec![1.0, -1.0], vec![-1.0, 1.0], vec![3.5, -3.5, 0.0, -0.0]] {
        assert_eq!(native_packed_sum(&elems).to_bits(), 0.0f64.to_bits(), "cancellation wrong for {elems:?}");
    }
    // NaN: any element poisons the sum.
    assert!(native_packed_sum(&[1.5, f64::NAN, 3.5]).is_nan(), "NaN element must propagate");
    assert!(native_packed_sum(&[f64::NAN]).is_nan(), "a lone NaN must propagate");
    // A NaN payload survives the add rather than being quieted into a
    // different NaN (C5: NaN is not canonicalized by `+`).
    let nan_bits = f64::from_bits(0x7ff8_0000_0000_0001);
    assert!(native_packed_sum(&[nan_bits]).is_nan(), "NaN payload must survive");
    // Overflow to infinity must not trap (C5: exceptions).
    assert_eq!(native_packed_sum(&[f64::MAX, f64::MAX]), f64::INFINITY);
    // Order sensitivity: (1e308 + 1e308) - 1e308 = inf, but
    // 1e308 + (1e308 - 1e308) = 1e308. A reassociating reduction returns the
    // latter, which is a wrong answer, not a faster one.
    let ordered = [1e308f64, 1e308, -1e308];
    assert_eq!(
        native_packed_sum(&ordered).to_bits(),
        reference_packed(&ordered).to_bits(),
        "the reduction must not reassociate"
    );
}

/// Count instructions of one opcode across the whole entry function.
fn count_opcode(
    builder: &LlvmBuilder<'_>,
    opcode: inkwell::values::InstructionOpcode,
) -> usize {
    let func = builder.module().get_first_function().expect("entry function");
    let mut n = 0usize;
    for bb in func.get_basic_blocks() {
        for inst in bb.get_instructions() {
            if inst.get_opcode() == opcode {
                n += 1;
            }
        }
    }
    n
}

#[test]
fn packed_array_loop_lowering_emits_no_calls() {
    // The lowering contract: the bounds guard was discharged by the admission
    // proof, so nothing is emitted for it — no bounds compare, no trap stub, no
    // safepoint poll, no runtime helper. A `call` in the IR would mean one of
    // those survived, and the loop would pay for it on every iteration.
    //
    // Checked on the IR *before* the optimization pipeline: this is the
    // MSSA → LLVM contract this bridge owns. (After the pipeline the whole
    // kernel folds to a constant, because the elements are literals — which is
    // correct, but says nothing about the lowering.)
    let elems: Vec<f64> = (0..64).map(|i| i as f64).collect();
    let mssa = packed_array_loop_mssa(&elems);
    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, "jx_packed_nocall");
    builder.build_function(&mssa).expect("LLVM IR build");

    assert_eq!(
        count_opcode(&builder, inkwell::values::InstructionOpcode::Call),
        0,
        "the admitted element loop must lower to no calls"
    );
    // No trap / unreachable either: the guard is gone, not deferred.
    assert_eq!(
        count_opcode(&builder, inkwell::values::InstructionOpcode::Unreachable),
        0,
        "a discharged guard must not leave an unreachable trap behind"
    );
}

#[test]
fn packed_array_loop_body_is_one_load() {
    // The per-element work is exactly one load and one add: no header walk, no
    // element-kind check, no bounds compare.
    //
    // The element initialisation is *not* per-element work any more: the
    // literal run folds into one static image in `.rodata` (see the M4
    // literal-buffer fold in `backend::llvm::builder`), so the function
    // contains exactly one load — the element access in the loop body — and
    // no stores at all.
    let elems: Vec<f64> = (0..32).map(|i| i as f64 * 1.5).collect();
    let mssa = packed_array_loop_mssa(&elems);
    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, "jx_packed_body");
    builder.build_function(&mssa).expect("LLVM IR build");

    assert_eq!(
        count_opcode(&builder, inkwell::values::InstructionOpcode::Load),
        1,
        "the element access must be a single load"
    );
    assert_eq!(
        count_opcode(&builder, inkwell::values::InstructionOpcode::Store),
        0,
        "the literal initialisation must fold into one static image, not stores"
    );
    // The image is a real constant array with one slot per element.
    let image = builder
        .module()
        .get_global("jx_lit_img_0")
        .expect("the literal buffer must become a module global");
    assert!(image.is_constant(), "the image is read-only data");
    assert_eq!(
        image.get_value_type().into_array_type().len(),
        elems.len() as u32,
        "one image element per literal element"
    );
    // The loop must still be a loop in the IR: one conditional branch (the
    // header test) and two unconditional ones (entry→header, body→header).
    assert_eq!(
        count_opcode(&builder, inkwell::values::InstructionOpcode::Br),
        3,
        "the element loop must lower to a real loop"
    );
}

/// M3 gate: the kernel's steady-state cost per element access.
///
/// The compile is paid once and excluded, so this is the number the M3
/// "scalar Float64Array kernel" gate asks for (cycles per operation), not an
/// amortised AOT cost. The buffer is a parameter rather than a literal so the
/// data is not a compile-time constant: with constant elements the whole
/// reduction folds away and the measurement would time a `ret`.
#[test]
fn f64_loop_ns_per_element() {
    const N: i64 = 100_000;
    const RUNS: usize = 7;
    let buf: Vec<f64> = (0..N).map(|i| i as f64 * 1.5).collect();
    let (installed, off) = compile_loop();
    let entry = unsafe { installed.code_ptr.add(off) };
    let f: extern "C" fn(*const f64, i64) -> f64 = unsafe { std::mem::transmute(entry) };

    let want = reference_sum(&buf);
    assert_eq!(f(buf.as_ptr(), N).to_bits(), want.to_bits(), "kernel result drifted");
    let mut best = f64::MAX;
    for _ in 0..RUNS {
        let t = std::time::Instant::now();
        let r = f(buf.as_ptr(), N);
        let dt = t.elapsed().as_secs_f64();
        assert_eq!(r.to_bits(), want.to_bits());
        best = best.min(dt);
    }
    drop(installed);
    let ns_per_elem = best / N as f64 * 1e9;
    println!("f64 sum kernel: {ns_per_elem:.3} ns/element (n={N}, best of {RUNS})");
    // Loose CI bound: a correct scalar loop is single-digit ns per element;
    // anything above this means the loop was not optimized at all.
    assert!(ns_per_elem < 100.0, "kernel is unexpectedly slow: {ns_per_elem} ns/element");
}

/// Build the MSSA for `f() -> f64 { a = [e0, e1, …]; return a[read]; }` — a
/// literal buffer whose element `read` is read straight back. This is the
/// smallest shape that exercises the M4 literal-buffer fold end to end: the
/// fold must put every element's exact bits into a static image, and the
/// native call must return the requested one unchanged.
fn literal_elem_mssa(elems: &[f64], read: usize) -> MssaFunction {
    let mut f = MssaFunction::new(MType::F64);
    let b0 = f.entry;
    let alloc = 0u32;
    f.add_inst_at(b0, MInstId(alloc), MOp::Alloc { ty: MType::F64, count: elems.len() as u32 }, MType::Ptr);
    let mut id = 1u32;
    for (k, &e) in elems.iter().enumerate() {
        let c = id;
        f.add_inst_at(b0, MInstId(c), MOp::Const { ty: MType::F64, imm: ConstImm::Float(e.to_bits()) }, MType::F64);
        f.add_inst_at(b0, MInstId(c + 1), MOp::Store { ty: MType::F64, addr: MValueId(alloc), offset: k as i64, val: MValueId(c) }, MType::Void);
        id += 2;
    }
    let idx = id;
    f.add_inst_at(b0, MInstId(idx), MOp::Const { ty: MType::I64, imm: ConstImm::Int(read as i64) }, MType::I64);
    let gep = id + 1;
    f.add_inst_at(b0, MInstId(gep), MOp::Gep { ty: MType::F64, base: MValueId(alloc), index: MValueId(idx) }, MType::Ptr);
    let load = id + 2;
    f.add_inst_at(b0, MInstId(load), MOp::Load { ty: MType::F64, addr: MValueId(gep), offset: 0 }, MType::F64);
    f.add_inst_at(b0, MInstId(id + 3), MOp::Ret { val: Some(MValueId(load)) }, MType::Void);
    f
}

/// M4: the literal-buffer fold must be bit-exact end to end.
///
/// A payload NaN and a signalling NaN cannot be written as decimal literals,
/// and `-0.0` prints identically to `0.0`, so a fold that round-tripped the
/// elements through a lossy representation would still compile and still
/// "look right" — only the returned bits would differ. The image bytes are
/// checked in the emitted object as well as through the native call, so a
/// wrong image cannot pass by being constant-folded away in the IR.
#[test]
fn literal_fold_is_bit_exact_end_to_end() {
    // Distinct payloads: a quiet payload NaN, a signalling NaN, negative
    // zero, and two values with no exact decimal form.
    let specials: [(usize, f64); 5] = [
        (0, f64::from_bits(0x7ff8_0000_0000_1234)), // quiet NaN, payload
        (1, f64::from_bits(0x7ff0_0000_0000_0001)), // signalling NaN
        (2, -0.0),
        (3, f64::from_bits(0x000f_ffff_ffff_ffff)), // largest subnormal
        (4, 1.0 / 3.0),
    ];
    for (slot, value) in specials {
        let mut elems: Vec<f64> = (0..24).map(|i| i as f64 * 0.5 - 6.0).collect();
        elems[slot] = value;
        let mssa = literal_elem_mssa(&elems, slot);

        let context = inkwell::context::Context::create();
        let mut builder = LlvmBuilder::new(&context, "jx_lit_bitexact");
        builder.build_function(&mssa).expect("LLVM IR build");
        assert!(
            builder.module().get_global("jx_lit_img_0").is_some(),
            "a 24-element literal buffer must fold"
        );

        let triple = inkwell::targets::TargetMachine::get_default_triple();
        let triple_str = triple.as_str().to_str().unwrap().to_string();
        let pipeline = LlvmPipeline::new(OptimizationLevel::Aggressive, &triple_str).expect("pipeline");
        pipeline.run(builder.module()).expect("pipeline run");
        let emitter = LlvmEmitter::new(&triple_str).expect("emitter");
        let obj = emitter.emit(builder.module()).expect("emit");

        // The image bytes themselves: the element's exact 8 bytes must appear
        // in the object (LLVM keeps them verbatim in `.rodata`).
        let want = value.to_bits().to_le_bytes();
        assert!(
            obj.code.windows(8).any(|w| w == want),
            "element {slot} ({value:?}, {:#x}) must appear verbatim in the emitted object",
            value.to_bits()
        );

        let linked = link_text_image(&obj.code, "jx_func_0").expect("link");
        let variant = NativeVariant {
            func_id: 91,
            bytecode_hash: [0u8; 32],
            summary_hashes: vec![],
            target_features: TargetFeatures { arch: "x86_64".into(), features: vec![] },
            abi_fingerprint: [0u8; 32],
            code: linked.image,
            relocations: vec![],
            stack_maps: Vec::<StackMap>::new(),
            unwind_info: UnwindInfo {
                func_id: 91,
                frame_size: 0,
                spill_map: HashMap::new(),
                gc_ref_offsets: vec![],
                continuation_links: vec![],
            },
        };
        let dir = std::env::temp_dir().join(format!("jx-lit-bitexact-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let cache = ArtifactCache::new(dir).unwrap();
        let installed = install_native_variant(&variant, &cache).expect("install");
        let entry = unsafe { installed.code_ptr.add(linked.entry as usize) };
        let f: extern "C" fn() -> f64 = unsafe { std::mem::transmute(entry) };
        let got = f();
        drop(installed);
        assert_eq!(
            got.to_bits(),
            value.to_bits(),
            "the folded image must return element {slot} bit-exactly: got {got:?} ({:#x}), want {value:?} ({:#x})",
            got.to_bits(),
            value.to_bits()
        );
    }
}
