//! Cranelift ↔ LLVM differential acceptance (FINAL.md §18 P5 "Cranelift parity").
//!
//! P5 asks for a second native backend behind the **same** JX-MSSA contract:
//! identical input, identical JX ABI, identical acceptance tests. This suite
//! is the parity half — every shape that the LLVM backend admits is compiled
//! through Cranelift from the *same* `MssaFunction` and the two results are
//! compared bit-exactly, plus the admission metrics the gate measures
//! (compile time, code size, execution time) are reported for both.
//!
//! Shapes covered: scalar, diamond, loop, multifn (direct calls), f64loop
//! (the M3 kernel, including NaN payloads and signed zero), condition
//! (`ToBoolean` on a branch condition — the shape `lower_cond_to_bool` admits;
//! `tests/cranelift_cond.rs` pins its semantics case by case), and throwing
//! (the M3 exceptional edge — the same unit through both backends must reach
//! for the same symbols).
//!
//! Feature-gated on BOTH backends: a differential test that only has one side
//! is not a differential test.

#![cfg(all(feature = "llvm-backend", feature = "cranelift-backend"))]

mod cranelift_common;

use cranelift_common::Compiled;
use jx_ir::artifact::cache::ArtifactCache;
use jx_ir::artifact::format::{InstalledVariant, NativeVariant, StackMap, TargetFeatures, UnwindInfo};
use jx_ir::artifact::install::install_native_variant;
use jx_ir::backend::cranelift::emit::{
    link_text_image as cl_link, symbol_sizes, CraneliftEmitter,
};
use jx_ir::backend::cranelift::builder::{HELPER_BLOCK_ROOT, HELPER_TAIL_ROOT};
use jx_ir::backend::cranelift::pipeline::{CraneliftOptLevel, CraneliftPipeline};
use jx_ir::backend::cranelift::CraneliftBuilder;
use jx_ir::backend::llvm::{
    link_text_image, LlvmBuilder, LlvmEmitter, LlvmPipeline, OptimizationLevel,
};
use jx_ir::backend::llvm::gc::{TransferRecord, TRANSFER_STUB_SYMBOL};
use jx_ir::backend::metal_dispatch::{runtime_helper_dispatch_id, RuntimeHelper};
use jx_ir::backend::mssa::{
    CmpOp, ConstImm, MBlockId, MInstId, MOp, MType, MValueId, MssaFunction,
};
use jx_ir::backend::mssa::continuation::frame::FrameLayout;
use jx_ir::backend::mssa::continuation::{build_exit_state_table, NativeExitIdentity};
use jx_ir::ir::pcssa::ids::EdgeId;
use jx_ir::reference::Heap as SemanticHeap;
use jx_ir::vm::bytecode::{Block, BytecodeFunction, BytecodeModule, Constant};
use jx_ir::vm::opcodes::Instr;
use std::collections::{BTreeMap, HashMap};

// ---------------------------------------------------------------------------
// Shapes — identical MSSA fed to both backends.
// ---------------------------------------------------------------------------

/// `fn(a: i64, b: i64) -> i64 { (a * 3 + b) - 7 }`
fn scalar_mssa() -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    f.params.push((MValueId(0), MType::I64));
    f.params.push((MValueId(1), MType::I64));
    let b0 = f.entry;
    f.add_inst_at(b0, MInstId(10), MOp::Const { ty: MType::I64, imm: ConstImm::Int(3) }, MType::I64);
    f.add_inst_at(b0, MInstId(11), MOp::Mul { ty: MType::I64, a: MValueId(0), b: MValueId(10) }, MType::I64);
    f.add_inst_at(b0, MInstId(12), MOp::Add { ty: MType::I64, a: MValueId(11), b: MValueId(1) }, MType::I64);
    f.add_inst_at(b0, MInstId(13), MOp::Const { ty: MType::I64, imm: ConstImm::Int(7) }, MType::I64);
    f.add_inst_at(b0, MInstId(14), MOp::Sub { ty: MType::I64, a: MValueId(12), b: MValueId(13) }, MType::I64);
    f.add_inst_at(b0, MInstId(15), MOp::Ret { val: Some(MValueId(14)) }, MType::Void);
    f
}

/// `fn(a: i64, b: i64) -> i64 { if (a > b) { a - b } else { b - a } }`
fn diamond_mssa() -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    f.params.push((MValueId(0), MType::I64));
    f.params.push((MValueId(1), MType::I64));
    let b0 = f.entry;
    let then_b = f.add_block();
    let else_b = f.add_block();
    let join_b = f.add_block();
    f.add_inst_at(
        b0,
        MInstId(10),
        MOp::ICmp { op: CmpOp::Gt, ty: MType::I64, a: MValueId(0), b: MValueId(1) },
        MType::I8,
    );
    f.add_inst_at(b0, MInstId(11), MOp::Br { cond: MValueId(10), then: then_b, els: else_b }, MType::Void);
    f.add_inst_at(then_b, MInstId(12), MOp::Sub { ty: MType::I64, a: MValueId(0), b: MValueId(1) }, MType::I64);
    f.add_inst_at(then_b, MInstId(13), MOp::Jump { target: join_b }, MType::Void);
    f.add_inst_at(else_b, MInstId(14), MOp::Sub { ty: MType::I64, a: MValueId(1), b: MValueId(0) }, MType::I64);
    f.add_inst_at(else_b, MInstId(15), MOp::Jump { target: join_b }, MType::Void);
    let mut ops = BTreeMap::new();
    ops.insert(EdgeId(0), (then_b, MValueId(12)));
    ops.insert(EdgeId(1), (else_b, MValueId(14)));
    f.add_inst_at(join_b, MInstId(16), MOp::Phi { block: join_b, operands: ops }, MType::I64);
    f.add_inst_at(join_b, MInstId(17), MOp::Ret { val: Some(MValueId(16)) }, MType::Void);
    f
}

/// `fn(n: i64) -> i64 { s = 0; i = n; while (i > 0) { s += i; i -= 1; } s }`
fn loop_mssa() -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    f.params.push((MValueId(0), MType::I64));
    let b0 = f.entry;
    let head = f.add_block();
    let body = f.add_block();
    let exit_b = f.add_block();
    f.add_inst_at(b0, MInstId(10), MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    f.add_inst_at(b0, MInstId(11), MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    f.add_inst_at(b0, MInstId(12), MOp::Jump { target: head }, MType::Void);
    let mut ops_i = BTreeMap::new();
    ops_i.insert(EdgeId(0), (b0, MValueId(0)));
    ops_i.insert(EdgeId(1), (body, MValueId(15)));
    f.add_inst_at(head, MInstId(13), MOp::Phi { block: head, operands: ops_i }, MType::I64);
    let mut ops_s = BTreeMap::new();
    ops_s.insert(EdgeId(0), (b0, MValueId(10)));
    ops_s.insert(EdgeId(1), (body, MValueId(16)));
    f.add_inst_at(head, MInstId(14), MOp::Phi { block: head, operands: ops_s }, MType::I64);
    f.add_inst_at(
        head,
        MInstId(17),
        MOp::ICmp { op: CmpOp::Gt, ty: MType::I64, a: MValueId(13), b: MValueId(10) },
        MType::I8,
    );
    f.add_inst_at(head, MInstId(18), MOp::Br { cond: MValueId(17), then: body, els: exit_b }, MType::Void);
    f.add_inst_at(body, MInstId(16), MOp::Add { ty: MType::I64, a: MValueId(14), b: MValueId(13) }, MType::I64);
    f.add_inst_at(body, MInstId(15), MOp::Sub { ty: MType::I64, a: MValueId(13), b: MValueId(11) }, MType::I64);
    f.add_inst_at(body, MInstId(19), MOp::Jump { target: head }, MType::Void);
    f.add_inst_at(exit_b, MInstId(20), MOp::Ret { val: Some(MValueId(14)) }, MType::Void);
    f
}

/// `fn helper(x: i64) -> i64 { x * x + 1 }`
fn helper_mssa() -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    f.params.push((MValueId(0), MType::I64));
    let b0 = f.entry;
    f.add_inst_at(b0, MInstId(10), MOp::Mul { ty: MType::I64, a: MValueId(0), b: MValueId(0) }, MType::I64);
    f.add_inst_at(b0, MInstId(11), MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    f.add_inst_at(b0, MInstId(12), MOp::Add { ty: MType::I64, a: MValueId(10), b: MValueId(11) }, MType::I64);
    f.add_inst_at(b0, MInstId(13), MOp::Ret { val: Some(MValueId(12)) }, MType::Void);
    f
}

/// `fn main(a: i64, b: i64) -> i64 { helper(a) + helper(b) }`
fn multifn_mssa() -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    f.params.push((MValueId(0), MType::I64));
    f.params.push((MValueId(1), MType::I64));
    let b0 = f.entry;
    f.add_inst_at(b0, MInstId(20), MOp::DirectCall { func: 7, args: vec![MValueId(0)], ret: MType::I64 }, MType::I64);
    f.add_inst_at(b0, MInstId(21), MOp::DirectCall { func: 7, args: vec![MValueId(1)], ret: MType::I64 }, MType::I64);
    f.add_inst_at(b0, MInstId(22), MOp::Add { ty: MType::I64, a: MValueId(20), b: MValueId(21) }, MType::I64);
    f.add_inst_at(b0, MInstId(23), MOp::Ret { val: Some(MValueId(22)) }, MType::Void);
    f.companions.push((7, helper_mssa()));
    f
}

/// `sum(a: f64*, n: i64) -> f64` — the M3 kernel.
fn f64loop_mssa() -> MssaFunction {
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
    f.add_inst_at(
        b1,
        MInstId(106),
        MOp::ICmp { op: CmpOp::Lt, ty: MType::I64, a: MValueId(104), b: MValueId(1) },
        MType::I8,
    );
    f.add_inst_at(b1, MInstId(107), MOp::Br { cond: MValueId(106), then: b2, els: b3 }, MType::Void);
    f.add_inst_at(b2, MInstId(108), MOp::Gep { ty: MType::F64, base: MValueId(0), index: MValueId(104) }, MType::Ptr);
    f.add_inst_at(b2, MInstId(109), MOp::Load { ty: MType::F64, addr: MValueId(108), offset: 0 }, MType::F64);
    f.add_inst_at(b2, MInstId(110), MOp::FAdd { ty: MType::F64, a: MValueId(105), b: MValueId(109) }, MType::F64);
    f.add_inst_at(b2, MInstId(111), MOp::Add { ty: MType::I64, a: MValueId(104), b: MValueId(102) }, MType::I64);
    f.add_inst_at(b2, MInstId(112), MOp::Jump { target: b1 }, MType::Void);
    f.add_inst_at(b3, MInstId(113), MOp::Ret { val: Some(MValueId(105)) }, MType::Void);
    f
}

/// `f(x: ty) -> i64 { if (x) { 1 } else { 0 } }` with the condition typed `ty`.
///
/// The condition is the parameter, so the machine type reaching `MOp::Br` is
/// exactly `ty`. This is the shape `lower_cond_to_bool` decides about: the
/// numeric half is lowered inline as `ToBoolean` and the boxed half declines
/// to JX-VM bytecode. `tests/cranelift_cond.rs` pins that decision case by
/// case; this suite pins that the two backends make the *same* decision and
/// that the admission metrics stay sane for it.
fn cond_tobool_mssa(ty: MType) -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    f.params.push((MValueId(100), ty));
    let b0 = f.entry;
    let then_b = f.add_block();
    let else_b = f.add_block();
    f.add_inst_at(b0, MInstId(101), MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    f.add_inst_at(b0, MInstId(102), MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    f.add_inst_at(b0, MInstId(103), MOp::Br { cond: MValueId(100), then: then_b, els: else_b }, MType::Void);
    f.add_inst_at(then_b, MInstId(104), MOp::Ret { val: Some(MValueId(101)) }, MType::Void);
    f.add_inst_at(else_b, MInstId(105), MOp::Ret { val: Some(MValueId(102)) }, MType::Void);
    f
}

/// The guarded-overflow recipe over two parameters, for `kind`:
/// `0` = add, `1` = sub, `2` = mul.
///
/// The Metal scalar bridge emits this shape for an `i32` add/sub/mul it cannot
/// prove overflow-free: the exact `i64` result, the branchless in-range test,
/// and a `Guard` whose failure is a native exit. Both backends lower the same
/// MSSA, so both must answer the same value for every in-range pair — and the
/// operands are *parameters*, so nothing folds before the checked instruction
/// is emitted.
fn guarded_overflow_mssa(kind: u8) -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    f.params.push((MValueId(100), MType::I64));
    f.params.push((MValueId(101), MType::I64));
    let b0 = f.entry;
    // `add_inst_at` takes an explicit id and returns nothing, so the value an
    // instruction defines is `MValueId(id.0)` by the MFunction convention.
    let v = |id: u32| MValueId(id);
    // Constants: the recipe's magic numbers only.
    f.add_inst_at(b0, MInstId(110), MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    f.add_inst_at(b0, MInstId(111), MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    f.add_inst_at(b0, MInstId(112), MOp::Const { ty: MType::I64, imm: ConstImm::Int(1i64 << 31) }, MType::I64);
    f.add_inst_at(b0, MInstId(113), MOp::Const { ty: MType::I64, imm: ConstImm::Int(1i64 << 32) }, MType::I64);
    f.add_inst_at(b0, MInstId(114), MOp::Const { ty: MType::I64, imm: ConstImm::Int(63) }, MType::I64);
    // a = p0 + 0, b = p1 + 0 — instruction-defined, so they are live at the
    // guard and travel in the exit's state map.
    f.add_inst_at(b0, MInstId(115), MOp::Add { ty: MType::I64, a: v(100), b: v(110) }, MType::I64);
    f.add_inst_at(b0, MInstId(116), MOp::Add { ty: MType::I64, a: v(101), b: v(110) }, MType::I64);
    // The guarded op itself.
    let arith = match kind {
        0 => MOp::Add { ty: MType::I64, a: v(115), b: v(116) },
        1 => MOp::Sub { ty: MType::I64, a: v(115), b: v(116) },
        _ => MOp::Mul { ty: MType::I64, a: v(115), b: v(116) },
    };
    f.add_inst_at(b0, MInstId(117), arith, MType::I64);
    // The longhand in-range test.
    f.add_inst_at(b0, MInstId(118), MOp::Add { ty: MType::I64, a: v(117), b: v(112) }, MType::I64);
    f.add_inst_at(b0, MInstId(119), MOp::ShrU { ty: MType::I64, a: v(118), b: v(114) }, MType::I64);
    f.add_inst_at(b0, MInstId(120), MOp::Sub { ty: MType::I64, a: v(111), b: v(119) }, MType::I64);
    f.add_inst_at(b0, MInstId(121), MOp::Sub { ty: MType::I64, a: v(118), b: v(113) }, MType::I64);
    f.add_inst_at(b0, MInstId(122), MOp::ShrU { ty: MType::I64, a: v(121), b: v(114) }, MType::I64);
    f.add_inst_at(b0, MInstId(123), MOp::Mul { ty: MType::I64, a: v(120), b: v(122) }, MType::I64);
    f.add_inst_at(b0, MInstId(124), MOp::Guard { cond: v(123), trap: 0 }, MType::I64);
    f.add_inst_at(b0, MInstId(125), MOp::Ret { val: Some(v(117)) }, MType::Void);
    f
}

/// A guarded `i32` add/sub/mul answers the exact sum through both backends.
///
/// The guard is a check, not a rewrite: when the `i32` result is in range the
/// native frame returns the value the program asked for, and the two backends
/// must agree on it bit-for-bit. The overflow intrinsic (LLVM) and the checked
/// instruction (Cranelift) are two spellings of the same test, so this is the
/// parity half of the fold.
#[test]
fn a_guarded_overflow_add_matches_across_backends() {
    for (kind, name) in [(0u8, "add"), (1, "sub"), (2, "mul")] {
        let mssa = guarded_overflow_mssa(kind);
        both_backends(&format!("guarded-overflow-{name}"), &mssa, 230 + kind as u32);
        let cl = cranelift_common::compile(&mssa, CraneliftOptLevel::Aggressive).expect("cl");
        let (lv, loff, ..) = compile_llvm(&mssa, "jx-diff-ovf-run", 240 + kind as u32);
        let kc: extern "C" fn(i64, i64) -> i64 = unsafe { std::mem::transmute(cl.entry_ptr()) };
        let kl: extern "C" fn(i64, i64) -> i64 =
            unsafe { std::mem::transmute(lv.code_ptr.add(loff)) };
        // In-range pairs only, per operation: an overflowing pair leaves native code
        // through the guard's exit, which is the transfer's own test elsewhere.
        // (A single shared list would overflow the multiply.)
        let pairs: &[(i64, i64)] = match kind {
            0 => &[(0, 0), (1, 2), (-5, 9), (2147483646, 1), (-2147483647, 0), (1000000, -1000000)],
            1 => &[(0, 0), (1, 2), (-5, 9), (2147483646, -1), (-2147483648, 0), (1000000, 1000000)],
            _ => &[(0, 0), (1, 2), (-5, 9), (46340, 46340), (-46340, 46340), (1000, -1000)],
        };
        for &(a, b) in pairs {
            let want = match kind {
                0 => a + b,
                1 => a - b,
                _ => a * b,
            };
            assert_eq!(kc(a, b), kl(a, b), "{name} ({a}, {b}): cranelift != llvm");
            assert_eq!(kc(a, b), want, "{name} ({a}, {b}): wrong value");
        }
    }
}

// ---------------------------------------------------------------------------
// The LLVM side of the differential.
// ---------------------------------------------------------------------------

/// Compile one MSSA function through the LLVM backend, exactly as
/// `tests/llvm_f64loop.rs` does, and install it (W^X).
///
/// Returns the installed variant, the entry offset, the wall-clock compile
/// time, and the emitted `.text` size — the same code-size measure the
/// Cranelift side reports, so the two numbers are comparable.
fn compile_llvm(mssa: &MssaFunction, tag: &str, func_id: u32) -> (InstalledVariant, usize, f64, u64) {
    let started = std::time::Instant::now();
    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, tag);
    builder.build_function(mssa).expect("LLVM IR build");
    let triple = inkwell::targets::TargetMachine::get_default_triple();
    let triple_str = triple.as_str().to_str().unwrap().to_string();
    let pipeline = LlvmPipeline::new(OptimizationLevel::Aggressive, &triple_str).expect("pipeline");
    pipeline.run(builder.module()).expect("pipeline run");
    let emitter = LlvmEmitter::new(&triple_str).expect("emitter");
    let obj = emitter.emit(builder.module()).expect("emit");
    let secs = started.elapsed().as_secs_f64();
    let (text, _) = jx_ir::backend::llvm::emit::extract_text_and_symbol(&obj.code, "jx_func_0")
        .expect("LLVM object must define jx_func_0");
    let code_bytes = text.len() as u64;
    let linked = link_text_image(&obj.code, "jx_func_0").expect("link");

    let variant = NativeVariant {
        func_id,
        bytecode_hash: [0u8; 32],
        summary_hashes: vec![],
        target_features: TargetFeatures { arch: "x86_64".into(), features: vec![] },
        abi_fingerprint: [0u8; 32],
        code: linked.image,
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
    let dir = std::env::temp_dir().join(format!("{tag}-diff-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cache = ArtifactCache::new(dir).unwrap();
    let installed = install_native_variant(&variant, &cache).expect("install");
    (installed, linked.entry as usize, secs, code_bytes)
}

/// The Cranelift-side code-size measure, matched to the LLVM one: the length
/// of the linked `.text` image rather than the sum of symbol sizes.
fn cl_text_bytes(c: &Compiled) -> u64 {
    jx_ir::backend::cranelift::emit::extract_text_and_symbol(&c.object, &c.symbol)
        .expect("cranelift object must define its entry symbol")
        .0
        .len() as u64
}

/// A side-by-side measurement of one shape through both backends.
struct Report {
    cl_secs: f64,
    llvm_secs: f64,
    cl_bytes: u64,
    llvm_bytes: u64,
}

fn report(shape: &str, r: &Report) {
    eprintln!(
        "[cranelift-parity] {shape}: compile cl={:.4}s llvm={:.4}s (cl/llvm={:.2}x) | code cl={}B llvm={}B (cl/llvm={:.2}x)",
        r.cl_secs,
        r.llvm_secs,
        r.cl_secs / r.llvm_secs.max(1e-9),
        r.cl_bytes,
        r.llvm_bytes,
        r.cl_bytes as f64 / r.llvm_bytes.max(1) as f64,
    );
}

/// Compile one shape both ways and check the admission metrics are sane.
///
/// The ordering assertions are deliberately loose: this is a differential
/// correctness suite, and a timing assertion tight enough to be meaningful
/// would be flaky enough to be disabled. What IS asserted is that both
/// backends emit non-trivial code and that Cranelift's code is not
/// pathologically larger — the "native code size" admission gate.
fn both_backends(shape: &str, mssa: &MssaFunction, func_id: u32) -> Report {
    let cl = cranelift_common::compile(mssa, CraneliftOptLevel::Aggressive)
        .unwrap_or_else(|e| panic!("{shape}: cranelift compile failed: {e}"));
    let (_, _, llvm_secs, llvm_bytes) = compile_llvm(mssa, &format!("jx-diff-{shape}"), func_id);
    let r = Report {
        cl_secs: cl.compile_secs,
        llvm_secs,
        cl_bytes: cl_text_bytes(&cl),
        llvm_bytes,
    };
    report(shape, &r);
    assert!(r.cl_bytes > 0 && r.llvm_bytes > 0, "{shape}: both backends must emit code");
    assert!(
        r.cl_bytes <= r.llvm_bytes * 8 + 512,
        "{shape}: cranelift code {}B is pathologically larger than LLVM's {}B",
        r.cl_bytes,
        r.llvm_bytes
    );
    r
}

// ---------------------------------------------------------------------------
// Differential correctness.
// ---------------------------------------------------------------------------

#[test]
fn scalar_matches_llvm() {
    let mssa = scalar_mssa();
    both_backends("scalar", &mssa, 201);
    let cl = cranelift_common::compile(&mssa, CraneliftOptLevel::Aggressive).expect("cl");
    let (lv, loff, ..) = compile_llvm(&mssa, "jx-diff-scalar-run", 202);
    let kc: extern "C" fn(i64, i64) -> i64 = unsafe { std::mem::transmute(cl.entry_ptr()) };
    let kl: extern "C" fn(i64, i64) -> i64 =
        unsafe { std::mem::transmute(lv.code_ptr.add(loff)) };
    for (a, b) in [
        (0i64, 0i64),
        (1, 2),
        (-5, 9),
        (1 << 40, -(1 << 20)),
        (i64::MIN / 4, i64::MAX / 4),
        (i64::MAX, i64::MIN),
    ] {
        // The oracle wraps, exactly like the machine: both backends compute
        // two's-complement i64 arithmetic, so the reference must too.
        let want = a.wrapping_mul(3).wrapping_add(b).wrapping_sub(7);
        assert_eq!(kc(a, b), kl(a, b), "scalar ({a}, {b}): cranelift != llvm");
        assert_eq!(kc(a, b), want, "scalar ({a}, {b}): wrong value");
    }
}

#[test]
fn multiblock_matches_llvm() {
    for (name, mssa, want) in [
        ("diamond", diamond_mssa(), 0u32),
        ("loop", loop_mssa(), 1),
    ] {
        both_backends(name, &mssa, 210 + want);
    }
    // Diamond.
    let mssa = diamond_mssa();
    let cl = cranelift_common::compile(&mssa, CraneliftOptLevel::Aggressive).expect("cl");
    let (lv, loff, ..) = compile_llvm(&mssa, "jx-diff-diamond-run", 212);
    let kc: extern "C" fn(i64, i64) -> i64 = unsafe { std::mem::transmute(cl.entry_ptr()) };
    let kl: extern "C" fn(i64, i64) -> i64 = unsafe { std::mem::transmute(lv.code_ptr.add(loff)) };
    for (a, b) in [(5i64, 3i64), (3, 5), (7, 7), (-4, -9), (0, 0)] {
        assert_eq!(kc(a, b), kl(a, b), "diamond ({a}, {b})");
        assert_eq!(kc(a, b), (a - b).abs(), "diamond ({a}, {b}) value");
    }
    // Loop.
    let mssa = loop_mssa();
    let cl = cranelift_common::compile(&mssa, CraneliftOptLevel::Aggressive).expect("cl");
    let (lv, loff, ..) = compile_llvm(&mssa, "jx-diff-loop-run", 213);
    let kc: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(cl.entry_ptr()) };
    let kl: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(lv.code_ptr.add(loff)) };
    for n in [0i64, 1, 2, 10, 1000, 12345, -5] {
        assert_eq!(kc(n), kl(n), "loop n={n}");
    }
}

#[test]
fn multifn_matches_llvm() {
    let mssa = multifn_mssa();
    both_backends("multifn", &mssa, 220);
    let cl = cranelift_common::compile(&mssa, CraneliftOptLevel::Aggressive).expect("cl");
    let (lv, loff, ..) = compile_llvm(&mssa, "jx-diff-multifn-run", 221);
    let kc: extern "C" fn(i64, i64) -> i64 = unsafe { std::mem::transmute(cl.entry_ptr()) };
    let kl: extern "C" fn(i64, i64) -> i64 = unsafe { std::mem::transmute(lv.code_ptr.add(loff)) };
    for (a, b) in [(0i64, 0i64), (1, 2), (-3, 4), (12, -7), (1 << 20, 1 << 20)] {
        assert_eq!(kc(a, b), kl(a, b), "multifn ({a}, {b})");
        assert_eq!(kc(a, b), (a * a + 1) + (b * b + 1), "multifn ({a}, {b}) value");
    }
}

/// `ToBoolean` on a branch condition, through both backends.
///
/// The condition is a JS *number*, so both backends lower the truthiness table
/// inline (`fcmp one <v>, 0.0`) instead of calling a helper. The oracle is the
/// canonical table, so this checks three things at once: Cranelift's answer,
/// LLVM's answer, and the table they both claim to implement.
#[test]
fn condition_to_boolean_matches_llvm() {
    let mssa = cond_tobool_mssa(MType::F64);
    both_backends("cond-tobool-f64", &mssa, 240);
    let cl = cranelift_common::compile(&mssa, CraneliftOptLevel::Aggressive).expect("cl");
    let (lv, loff, ..) = compile_llvm(&mssa, "jx-diff-cond-tobool-f64-run", 241);
    let kc: extern "C" fn(f64) -> i64 = unsafe { std::mem::transmute(cl.entry_ptr()) };
    let kl: extern "C" fn(f64) -> i64 = unsafe { std::mem::transmute(lv.code_ptr.add(loff)) };
    for x in [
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
    ] {
        let want = i64::from(jx_ir::runtime::coercion::to_boolean(&jx_ir::runtime::value::Value::Float(x)));
        assert_eq!(kc(x), kl(x), "cond-tobool f64 {x}: cranelift != llvm");
        assert_eq!(kc(x), want, "cond-tobool f64 {x}: both backends disagree with the table");
    }

    // The `f32` half: the value is widened before the compare, so a missing
    // widening is a wrong branch rather than a build error.
    let mssa = cond_tobool_mssa(MType::F32);
    both_backends("cond-tobool-f32", &mssa, 242);
    let cl = cranelift_common::compile(&mssa, CraneliftOptLevel::Aggressive).expect("cl");
    let (lv, loff, ..) = compile_llvm(&mssa, "jx-diff-cond-tobool-f32-run", 243);
    let kc: extern "C" fn(f32) -> i64 = unsafe { std::mem::transmute(cl.entry_ptr()) };
    let kl: extern "C" fn(f32) -> i64 = unsafe { std::mem::transmute(lv.code_ptr.add(loff)) };
    for x in [0.0f32, -0.0, f32::NAN, 1.5, -2.5, f32::INFINITY, f32::MIN_POSITIVE] {
        let want = i64::from(jx_ir::runtime::coercion::to_boolean(&jx_ir::runtime::value::Value::Float(f64::from(x))));
        assert_eq!(kc(x), kl(x), "cond-tobool f32 {x}: cranelift != llvm");
        assert_eq!(kc(x), want, "cond-tobool f32 {x}: both backends disagree with the table");
    }

    // The integer half is the pre-existing truncation contract, and it is the
    // one place "low bit" and "non-zero" disagree — so it is the case that
    // proves both backends truncate rather than test for zero.
    let mssa = cond_tobool_mssa(MType::I64);
    let cl = cranelift_common::compile(&mssa, CraneliftOptLevel::Aggressive).expect("cl");
    let (lv, loff, ..) = compile_llvm(&mssa, "jx-diff-cond-tobool-i64-run", 244);
    let kc: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(cl.entry_ptr()) };
    let kl: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(lv.code_ptr.add(loff)) };
    for x in [0i64, 1, 2, 3, -1, -2, i64::MAX, i64::MIN] {
        assert_eq!(kc(x), kl(x), "cond-tobool i64 {x}: cranelift != llvm");
        assert_eq!(kc(x), x & 1, "cond-tobool i64 {x}: both backends must truncate to the low bit");
    }
}

#[test]
fn f64loop_matches_llvm_bit_exactly() {
    let mssa = f64loop_mssa();
    both_backends("f64loop", &mssa, 230);
    let cl = cranelift_common::compile(&mssa, CraneliftOptLevel::Aggressive).expect("cl");
    let (lv, loff, ..) = compile_llvm(&mssa, "jx-diff-f64loop-run", 231);
    let kc: extern "C" fn(*const f64, i64) -> f64 = unsafe { std::mem::transmute(cl.entry_ptr()) };
    let kl: extern "C" fn(*const f64, i64) -> f64 =
        unsafe { std::mem::transmute(lv.code_ptr.add(loff)) };

    let buffers: Vec<Vec<f64>> = vec![
        vec![],
        vec![3.5],
        vec![1.0, -1.0],
        (0..1000).map(|i| (i as f64) * 0.5 - 250.0).collect(),
        (0..100_000).map(|i| (i as f64) / 7.0).collect(),
        vec![f64::INFINITY, -f64::INFINITY, 1.0],
        vec![f64::NAN, 1.0, f64::INFINITY, -f64::INFINITY],
        vec![f64::from_bits(0x7ff8_0000_0000_0001), f64::INFINITY, -f64::INFINITY],
        vec![-0.0, 0.0, -0.0],
    ];
    for buf in &buffers {
        let rc = kc(buf.as_ptr(), buf.len() as i64);
        let rl = kl(buf.as_ptr(), buf.len() as i64);
        assert_eq!(
            rc.to_bits(),
            rl.to_bits(),
            "f64loop: cranelift {rc:?} != llvm {rl:?} for len {}",
            buf.len()
        );
        let reference: f64 = buf.iter().fold(0.0f64, |a, b| a + b);
        assert_eq!(
            rc.to_bits(),
            reference.to_bits(),
            "f64loop: cranelift disagrees with the reference for len {}",
            buf.len()
        );
    }
}

#[test]
fn execution_time_is_reported_for_both_backends() {
    // The M3 gate measures execution time as well as compile time. This is a
    // report, not a race: a throughput assertion tight enough to be meaningful
    // on a shared machine would be flaky, so the numbers go to the log and the
    // only assertion is that both kernels actually run the same workload.
    let mssa = f64loop_mssa();
    let cl = cranelift_common::compile(&mssa, CraneliftOptLevel::Aggressive).expect("cl");
    let (lv, loff, ..) = compile_llvm(&mssa, "jx-diff-f64loop-exec", 240);
    let kc: extern "C" fn(*const f64, i64) -> f64 = unsafe { std::mem::transmute(cl.entry_ptr()) };
    let kl: extern "C" fn(*const f64, i64) -> f64 =
        unsafe { std::mem::transmute(lv.code_ptr.add(loff)) };

    let buf: Vec<f64> = (0..200_000).map(|i| (i as f64) / 3.0).collect();
    let iters = 20;

    let t = std::time::Instant::now();
    let mut acc_c = 0.0f64;
    for _ in 0..iters {
        acc_c += kc(buf.as_ptr(), buf.len() as i64);
    }
    let cl_exec = t.elapsed().as_secs_f64() / iters as f64;

    let t = std::time::Instant::now();
    let mut acc_l = 0.0f64;
    for _ in 0..iters {
        acc_l += kl(buf.as_ptr(), buf.len() as i64);
    }
    let llvm_exec = t.elapsed().as_secs_f64() / iters as f64;

    eprintln!(
        "[cranelift-parity] f64loop exec: cl={:.4}s llvm={:.4}s per pass (cl/llvm={:.2}x)",
        cl_exec,
        llvm_exec,
        cl_exec / llvm_exec.max(1e-9)
    );
    assert_eq!(
        acc_c.to_bits(),
        acc_l.to_bits(),
        "both backends must produce the same accumulated result"
    );
    assert!(cl_exec > 0.0 && llvm_exec > 0.0);
}

#[test]
fn cranelift_object_is_self_contained_for_every_shape() {
    // A standalone AOT artifact must ship no undefined symbols for these
    // shapes: an unresolved runtime helper would be linked into an image that
    // jumps to an address nothing defines.
    for (name, mssa) in [
        ("scalar", scalar_mssa()),
        ("diamond", diamond_mssa()),
        ("loop", loop_mssa()),
        ("multifn", multifn_mssa()),
        ("f64loop", f64loop_mssa()),
    ] {
        let c = cranelift_common::compile(&mssa, CraneliftOptLevel::Aggressive)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let undef = cranelift_common::undefined_symbols(&c.object);
        assert!(undef.is_empty(), "{name}: undefined symbols {undef:?}");
        let sizes = symbol_sizes(&c.object).expect("symbol sizes");
        assert!(sizes.values().all(|&s| s > 0), "{name}: every function must have code");
        let _ = cl_link; // the linker is exercised by `compile`
    }
}

#[test]
fn cranelift_and_llvm_agree_on_the_entry_symbol() {
    // Both backends must name the entry `jx_func_<entry block id>`, or the
    // dispatcher cannot select one backend for a variant built by the other
    // (and `link_text_image` cannot find the entry in either object).
    let mssa = scalar_mssa();
    let entry = format!("jx_func_{}", mssa.entry.0);

    let cl = cranelift_common::compile(&mssa, CraneliftOptLevel::Aggressive).expect("cl");
    assert_eq!(cl.symbol, entry, "cranelift entry symbol");
    jx_ir::backend::cranelift::emit::extract_text_and_symbol(&cl.object, &entry)
        .expect("cranelift object must define the entry symbol");

    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, "jx-diff-sym");
    builder.build_function(&mssa).expect("LLVM IR build");
    let triple = inkwell::targets::TargetMachine::get_default_triple();
    let triple_str = triple.as_str().to_str().unwrap().to_string();
    let pipeline = LlvmPipeline::new(OptimizationLevel::Aggressive, &triple_str).expect("pipeline");
    pipeline.run(builder.module()).expect("pipeline run");
    let emitter = LlvmEmitter::new(&triple_str).expect("emitter");
    let obj = emitter.emit(builder.module()).expect("emit");
    jx_ir::backend::llvm::emit::extract_text_and_symbol(&obj.code, &entry)
        .expect("LLVM object must define the same entry symbol");
}

// ---------------------------------------------------------------------------
// The M3 exceptional edge: one throwing unit through both backends.
// ---------------------------------------------------------------------------

/// Add one instruction to `block` and return the value it defines.
fn def(mssa: &mut MssaFunction, block: MBlockId, op: MOp, ty: MType) -> MValueId {
    MValueId(mssa.add_inst(block, op, ty).0)
}

/// `fn(i: i64) -> i64` — a counted loop whose tail throws the loop-carried
/// value instead of returning it.
///
/// `MOp::Throw` is classified by the producer's `exit_kind_of`, so this shape
/// goes through the real producer path: `build_exit_state_table` derives the
/// exceptional exit, its phase and its live set on its own rather than being
/// handed a map a test made up. That is what makes it a differential input —
/// the LLVM backend reads the same table the Cranelift backend does, so a
/// disagreement between them is a backend bug, not a harness difference.
fn throwing_mssa() -> MssaFunction {
    let mut mssa = MssaFunction::new(MType::I64);
    let b0 = mssa.entry;
    let b1 = mssa.add_block();
    let b2 = mssa.add_block();
    let b3 = mssa.add_block();

    let i0 = def(&mut mssa, b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let three = def(&mut mssa, b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(3) }, MType::I64);
    let one = def(&mut mssa, b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    def(&mut mssa, b0, MOp::Jump { target: b1 }, MType::Void);

    let mut ops_i = BTreeMap::new();
    ops_i.insert(EdgeId(0), (b0, i0));
    let phi_i = def(&mut mssa, b1, MOp::Phi { block: b1, operands: ops_i }, MType::I64);
    let cmp = def(
        &mut mssa,
        b1,
        MOp::ICmp { op: CmpOp::Lt, ty: MType::I64, a: phi_i, b: three },
        MType::I8,
    );
    def(&mut mssa, b1, MOp::Br { cond: cmp, then: b2, els: b3 }, MType::Void);

    let i2 = def(&mut mssa, b2, MOp::Add { ty: MType::I64, a: phi_i, b: one }, MType::I64);
    def(&mut mssa, b2, MOp::Jump { target: b1 }, MType::Void);

    // A value defined in the exit block, so the producer's exit-state map has
    // something live to hand over: this block has neither a definition nor a
    // parameter of its own, and an exit map with an empty live set is a
    // different (also fail-closed) case.
    let tag = def(&mut mssa, b3, MOp::Const { ty: MType::I64, imm: ConstImm::Int(7) }, MType::I64);
    let _ = tag;
    def(&mut mssa, b3, MOp::Throw { val: phi_i }, MType::Void);

    if let MOp::Phi { operands, .. } = &mut mssa.insts.get_mut(&MInstId(phi_i.0)).unwrap().op {
        operands.insert(EdgeId(1), (b2, i2));
    }
    mssa
}

/// The PC the producer's exit maps resume at.
const RESUME_PC: u64 = 0x1000;

/// A one-instruction module the VM can resume into: `r0 = 42; return r0`.
fn resume_module() -> BytecodeModule {
    BytecodeModule::new(
        vec![BytecodeFunction {
            name: "<resume>".into(),
            param_count: 0,
            register_count: 1,
            constants: vec![Constant::Int(42)],
            blocks: vec![Block {
                instrs: vec![Instr::Const { dst: 0, k: 0 }, Instr::Ret { val: 0 }],
            }],
            handlers: vec![],
            markers: vec![],
            src_map: vec![],
        }],
        0,
    )
}

/// The identity a transfer out of the entry function must carry.
///
/// Derived from a real module and a real heap, so it is the identity the
/// receiver recomputes rather than a literal a test made up.
fn transfer_identity() -> NativeExitIdentity {
    let module = resume_module();
    let heap = SemanticHeap::new();
    NativeExitIdentity::establish(&module, &heap, module.entry)
}

/// The producer's records for every VM-transferring exit of `mssa`.
fn producer_records(mssa: &MssaFunction) -> HashMap<MInstId, TransferRecord> {
    let layout = FrameLayout::new(mssa);
    let table = build_exit_state_table(mssa, &layout, RESUME_PC);
    let identity = transfer_identity();
    table
        .vm_transfer_exits()
        .filter_map(|(inst, map)| TransferRecord::from_exit(map, Some(identity)).map(|r| (inst, r)))
        .collect()
}

/// Compile `mssa` through Cranelift with `records` installed as the exits'
/// transfer records, and return the emitted object plus its `.text` size.
///
/// Admission runs here exactly as it runs for the shipped shapes: the
/// Cranelift verifier over every built function, then the C4 machine-map
/// coverage check against the MSSA function. Neither is weakened for the
/// exceptional edge.
fn cl_throwing_object(
    mssa: &MssaFunction,
    records: HashMap<MInstId, TransferRecord>,
) -> (Vec<u8>, u64) {
    let mut builder = CraneliftBuilder::new("jx_cl_exc");
    builder.set_transfer_records(records);
    builder.build_function(mssa).expect("MSSA → Cranelift IR must build");
    let pipeline = CraneliftPipeline::new(CraneliftOptLevel::Aggressive).expect("isa");
    let isa = pipeline.isa().expect("isa handle");
    builder
        .verify_with(&*isa)
        .expect("the Cranelift verifier must accept the built IR");
    builder
        .verify_machine_map_coverage(mssa)
        .expect("C4 machine-map coverage");
    let emitter = CraneliftEmitter::new(isa, "jx_cl_exc").expect("emitter");
    let emitted = emitter.compile(&builder, mssa).expect("emit");
    let symbol = builder.entry_symbol().to_string();
    let (text, _) =
        jx_ir::backend::cranelift::emit::extract_text_and_symbol(&emitted.code, &symbol)
            .expect("cranelift object must define its entry symbol");
    (emitted.code, text.len() as u64)
}

/// Compile `mssa` through the LLVM backend with `records` installed, and
/// return the emitted object plus its `.text` size.
fn llvm_throwing_object(
    mssa: &MssaFunction,
    records: HashMap<MInstId, TransferRecord>,
    tag: &str,
) -> (Vec<u8>, u64) {
    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, tag);
    builder.set_transfer_records(records);
    builder.build_function(mssa).expect("LLVM IR build");
    builder
        .verify_machine_map_coverage(mssa)
        .expect("C4 machine-map coverage");
    let triple = inkwell::targets::TargetMachine::get_default_triple();
    let triple_str = triple.as_str().to_str().unwrap().to_string();
    let pipeline = LlvmPipeline::new(OptimizationLevel::Aggressive, &triple_str).expect("pipeline");
    pipeline.run(builder.module()).expect("pipeline run");
    let emitter = LlvmEmitter::new(&triple_str).expect("emitter");
    let obj = emitter.emit(builder.module()).expect("emit");
    let entry = format!("jx_func_{}", mssa.entry.0);
    let (text, _) = jx_ir::backend::llvm::emit::extract_text_and_symbol(&obj.code, &entry)
        .expect("LLVM object must define its entry symbol");
    (obj.code, text.len() as u64)
}

#[test]
fn throwing_shape_matches_llvm_on_admission_metrics() {
    // The M3 gate measures compile time and native code size for every shape
    // it admits, and an exceptional edge is a shape: the transfer call, the
    // spill frame it reads and the status split around it are all code the
    // recordless fallback does not emit. Measuring only the arithmetic
    // shapes would leave the exceptional path unmeasured.
    let mssa = throwing_mssa();
    let records = producer_records(&mssa);
    assert!(!records.is_empty(), "the producer must name the exceptional exit");

    let started = std::time::Instant::now();
    let (_cl_obj, cl_bytes) = cl_throwing_object(&mssa, records.clone());
    let cl_secs = started.elapsed().as_secs_f64();

    let started = std::time::Instant::now();
    let (_ll_obj, llvm_bytes) = llvm_throwing_object(&mssa, records, "jx-diff-throwing");
    let llvm_secs = started.elapsed().as_secs_f64();

    report("throwing", &Report { cl_secs, llvm_secs, cl_bytes, llvm_bytes });
    assert!(cl_bytes > 0 && llvm_bytes > 0, "throwing: both backends must emit code");
    assert!(
        cl_bytes <= llvm_bytes * 8 + 512,
        "throwing: cranelift code {cl_bytes}B is pathologically larger than LLVM's {llvm_bytes}B"
    );
}

#[test]
fn both_backends_import_the_same_symbols_for_a_throwing_shape() {
    // What a throw *means* is a property of the lowering, and the object's
    // import set is where that property becomes observable: an admitted exit
    // reaches for the transfer stub and never for the generic `jx_throw`,
    // and a refused one does the opposite. Both backends must make the same
    // choice from the same MSSA and the same producer records — otherwise the
    // dispatcher could not substitute one backend's artifact for the other's.
    //
    // The execution half of this differential — what the receiver is handed,
    // bit for bit, and what the VM does when it resumes — lives in
    // `tests/cranelift_exceptions.rs`, which forks a child so that a trap is
    // observable rather than fatal.
    let mssa = throwing_mssa();
    let admitted = producer_records(&mssa);
    assert!(!admitted.is_empty(), "the producer must name the exceptional exit");

    // The same records with the identity stripped: the receiver would refuse
    // them on arrival, so both backends must refuse them before emitting.
    let anonymous: HashMap<MInstId, TransferRecord> = admitted
        .iter()
        .map(|(inst, rec)| (*inst, TransferRecord { identity: None, ..rec.clone() }))
        .collect();

    for (label, records, want_stub, want_throw) in [
        ("admitted", admitted.clone(), true, false),
        ("anonymous", anonymous, false, true),
        ("refused", HashMap::new(), false, true),
    ] {
        let (cl_obj, _) = cl_throwing_object(&mssa, records.clone());
        let (ll_obj, _) = llvm_throwing_object(&mssa, records, "jx-diff-throwing-imports");
        let mut cl_undef = jx_ir::backend::cranelift::emit::extract_undefined_symbols(&cl_obj)
            .expect("cranelift undefined symbols");
        let mut ll_undef = jx_ir::backend::llvm::emit::extract_undefined_symbols(&ll_obj)
            .expect("llvm undefined symbols");
        cl_undef.sort();
        ll_undef.sort();
        assert_eq!(
            cl_undef, ll_undef,
            "{label}: the two backends must import the same symbols for the same unit"
        );
        let has = |symbol: &str| cl_undef.iter().any(|u| u == symbol);
        assert_eq!(
            has(TRANSFER_STUB_SYMBOL),
            want_stub,
            "{label}: transfer stub import, got {cl_undef:?}"
        );
        assert_eq!(
            has("jx_throw"),
            want_throw,
            "{label}: jx_throw import, got {cl_undef:?}"
        );
    }
}

/// `fn(obj: Ptr) -> Ptr` — a try/throw whose live set is one boxed register.
///
/// The tagged twin of [`throwing_mssa`]: the thrown value is a bytecode
/// register (`MType::Ptr`), so the producer's exit map names it as a GC
/// reference and the lowering stamps it as a root handle. Every value at the
/// bytecode boundary is `Ptr`, so this is the shape the payload tag exists
/// for — and the shape where the two backends' tag stamping could most
/// easily diverge, because Cranelift has no reference type.
fn throwing_ptr_mssa() -> MssaFunction {
    let mut f = MssaFunction::new(MType::Ptr);
    f.params.push((MValueId(1), MType::Ptr));
    let entry = f.entry;
    let body = f.add_block();
    let catch = f.add_block();
    f.add_inst_at(
        entry,
        MInstId(0),
        MOp::TryEnter {
            body,
            catch,
            finally: None,
        },
        MType::Void,
    );
    f.add_inst_at(body, MInstId(2), MOp::Throw { val: MValueId(1) }, MType::Void);
    f.add_inst_at(
        catch,
        MInstId(3),
        MOp::Ret {
            val: Some(MValueId(1)),
        },
        MType::Ptr,
    );
    f
}

/// The root-handle throw shape is admitted by both backends: the same
/// symbols, the transfer stub and not `jx_throw`.
///
/// What the objects show here is that both backends make the same admission
/// decision from the same producer records — a boxed live value is a GC
/// reference on both, and neither backend may decline an exit the other
/// admits, or the dispatcher could not substitute one artifact for the
/// other's. What the receiver observes — the payload tags themselves, byte
/// for byte — is pinned in `tests/cranelift_exceptions.rs`.
#[test]
fn both_backends_admit_the_root_handle_throw_shape() {
    let mssa = throwing_ptr_mssa();
    let admitted = producer_records(&mssa);
    assert!(!admitted.is_empty(), "the producer must name the exceptional exit");
    assert_eq!(
        admitted.values().next().expect("a record").gc_refs.len(),
        1,
        "a boxed live value is a GC reference on the producer's side"
    );

    let (cl_obj, _) = cl_throwing_object(&mssa, admitted.clone());
    let (ll_obj, _) = llvm_throwing_object(&mssa, admitted, "jx-diff-throwing-ptr");
    let mut cl_undef = jx_ir::backend::cranelift::emit::extract_undefined_symbols(&cl_obj)
        .expect("cranelift undefined symbols");
    let mut ll_undef = jx_ir::backend::llvm::emit::extract_undefined_symbols(&ll_obj)
        .expect("llvm undefined symbols");
    cl_undef.sort();
    ll_undef.sort();
    assert_eq!(
        cl_undef, ll_undef,
        "the two backends must import the same symbols for the same unit"
    );
    let has = |symbol: &str| cl_undef.iter().any(|u| u == symbol);
    assert!(
        has(TRANSFER_STUB_SYMBOL),
        "the root-handle exit must transfer, got {cl_undef:?}"
    );
    assert!(
        !has("jx_throw"),
        "an admitted throw must not also report to the generic runtime, got {cl_undef:?}"
    );
}

// ---------------------------------------------------------------------------
// Variadic runtime-helper calls — one wire form, two backends.
// ---------------------------------------------------------------------------

/// `callee = p0; this = p1; <tail>; _ = jx_rt_call(callee, this, tail...); return _`.
///
/// The result is returned rather than dropped so the ok path stays live: the
/// status dispatch, the result load and the tag check are all part of what a
/// variadic call site emits, and a differential that dropped the result would
/// be comparing two dead tails.
fn variadic_call_mssa(tail: usize) -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    for i in 0..(2 + tail) as u32 {
        f.params.push((MValueId(100 + i), MType::I64));
    }
    let args: Vec<MValueId> = (0..(2 + tail) as u32).map(|i| MValueId(100 + i)).collect();
    let call = f.add_inst(
        f.entry,
        MOp::HelperCall {
            helper: runtime_helper_dispatch_id(RuntimeHelper::CallFunction),
            args,
            ret: MType::I64,
        },
        MType::I64,
    );
    f.add_inst(f.entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::Void);
    f
}

/// A call with fewer slots than the two the encoding pins.
fn short_call_mssa() -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    f.params.push((MValueId(100), MType::I64));
    let call = f.add_inst(
        f.entry,
        MOp::HelperCall {
            helper: runtime_helper_dispatch_id(RuntimeHelper::CallFunction),
            args: vec![MValueId(100)],
            ret: MType::I64,
        },
        MType::I64,
    );
    f.add_inst(f.entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::Void);
    f
}

/// A wider call to a NON-variadic helper: `AllocObject` pins two raw slots.
fn too_wide_for_fixed_helper_mssa() -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    for i in 0..3u32 {
        f.params.push((MValueId(100 + i), MType::I64));
    }
    let args: Vec<MValueId> = (0..3u32).map(|i| MValueId(100 + i)).collect();
    let call = f.add_inst(
        f.entry,
        MOp::HelperCall {
            helper: runtime_helper_dispatch_id(RuntimeHelper::AllocObject),
            args,
            ret: MType::I64,
        },
        MType::I64,
    );
    f.add_inst(f.entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::Void);
    f
}

/// A helper whose wire encoding is not pinned at all.
fn unpinned_helper_mssa() -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    f.params.push((MValueId(100), MType::I64));
    f.params.push((MValueId(101), MType::I64));
    let call = f.add_inst(
        f.entry,
        MOp::HelperCall {
            helper: runtime_helper_dispatch_id(RuntimeHelper::GetProperty),
            args: vec![MValueId(100), MValueId(101)],
            ret: MType::I64,
        },
        MType::I64,
    );
    f.add_inst(f.entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::Void);
    f
}

/// A dispatch id with no table row.
fn unknown_helper_mssa() -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    let call = f.add_inst(
        f.entry,
        MOp::HelperCall { helper: 0x8000_0fff, args: vec![], ret: MType::I64 },
        MType::I64,
    );
    f.add_inst(f.entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::Void);
    f
}

/// What one backend's lowering of a helper-call unit produced.
///
/// The unit is NOT linked or installed: a helper call leaves `jx_rt_call`
/// undefined by design (the shim is linked in by whoever assembles the final
/// image), and an unresolved external in a standalone artifact is exactly the
/// property the import set records. What is compared is therefore the object,
/// its entry's `.text`, its imports and its safepoint root set.
struct HelperLowering {
    /// Emitted object bytes.
    object: Vec<u8>,
    /// `.text` length of the entry function.
    text_bytes: u64,
    /// Sorted symbols the object leaves undefined.
    undefined: Vec<String>,
    /// Sorted synthetic (non-MSSA) root ids in the call site's safepoint map.
    synthetic_roots: Vec<u32>,
    /// Total entries in that map — the live MSSA values plus the synthetics.
    root_count: usize,
}

impl HelperLowering {
    fn imports(&self, symbol: &str) -> bool {
        self.undefined.iter().any(|s| s == symbol)
    }
}

/// Lower a helper-call unit through Cranelift, with the full admission path.
fn cl_helper_lowering(mssa: &MssaFunction) -> HelperLowering {
    let mut builder = CraneliftBuilder::new("jx_cl_helper");
    builder
        .build_function(mssa)
        .expect("MSSA → Cranelift IR must build");
    let pipeline = CraneliftPipeline::new(CraneliftOptLevel::Aggressive).expect("isa");
    let isa = pipeline.isa().expect("isa handle");
    builder
        .verify_with(&*isa)
        .expect("the Cranelift verifier must accept the built IR");
    builder
        .verify_machine_map_coverage(mssa)
        .expect("C4 machine-map coverage");
    let emitter = CraneliftEmitter::new(isa, "jx_cl_helper").expect("emitter");
    let emitted = emitter.compile(&builder, mssa).expect("emit");
    let symbol = builder.entry_symbol().to_string();
    let (text, _) = jx_ir::backend::cranelift::emit::extract_text_and_symbol(&emitted.code, &symbol)
        .expect("cranelift object must define its entry symbol");
    let mut undefined = jx_ir::backend::cranelift::emit::extract_undefined_symbols(&emitted.code)
        .expect("cranelift undefined symbols");
    undefined.sort();
    let maps = builder.safepoint_maps();
    assert_eq!(maps.len(), 1, "one safepoint per call site");
    let entries = &maps[0].entries;
    let mut synthetic_roots: Vec<u32> = entries
        .iter()
        .map(|(v, _)| *v)
        .filter(|v| v.0 >= HELPER_TAIL_ROOT.0)
        .map(|v| v.0)
        .collect();
    synthetic_roots.sort();
    HelperLowering {
        object: emitted.code,
        text_bytes: text.len() as u64,
        undefined,
        synthetic_roots,
        root_count: entries.len(),
    }
}

/// Lower a helper-call unit through LLVM, with the same admission path.
fn ll_helper_lowering(mssa: &MssaFunction) -> HelperLowering {
    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, "jx_llvm_helper");
    builder
        .build_function(mssa)
        .expect("MSSA → LLVM IR must build");
    builder
        .verify_machine_map_coverage(mssa)
        .expect("C4 machine-map coverage");
    let triple = inkwell::targets::TargetMachine::get_default_triple();
    let triple_str = triple.as_str().to_str().unwrap().to_string();
    let pipeline = LlvmPipeline::new(OptimizationLevel::Aggressive, &triple_str).expect("pipeline");
    pipeline.run(builder.module()).expect("pipeline run");
    let emitter = LlvmEmitter::new(&triple_str).expect("emitter");
    let obj = emitter.emit(builder.module()).expect("emit");
    let entry = format!("jx_func_{}", mssa.entry.0);
    let (text, _) = jx_ir::backend::llvm::emit::extract_text_and_symbol(&obj.code, &entry)
        .expect("LLVM object must define its entry symbol");
    let mut undefined = jx_ir::backend::llvm::emit::extract_undefined_symbols(&obj.code)
        .expect("llvm undefined symbols");
    undefined.sort();
    let maps = &builder.safepoint_maps;
    assert_eq!(maps.len(), 1, "one safepoint per call site");
    let entries = &maps[0].entries;
    let mut synthetic_roots: Vec<u32> = entries
        .iter()
        .map(|(v, _)| *v)
        .filter(|v| v.0 >= HELPER_TAIL_ROOT.0)
        .map(|v| v.0)
        .collect();
    synthetic_roots.sort();
    HelperLowering {
        object: obj.code,
        text_bytes: text.len() as u64,
        undefined,
        synthetic_roots,
        root_count: entries.len(),
    }
}

#[test]
fn both_backends_admit_the_same_variadic_wire_forms() {
    // The wire form is a property of the shared dispatch table, not of a
    // backend: `helper_wire_arity` says `CallFunction` is two fixed slots plus
    // a variadic tail, and both lowerings read that one function. So the
    // observable consequences must match on both sides — the call reaches the
    // shim, the frame's root set is the same set, and neither backend drops a
    // live value on the floor.
    //
    // The widths cover the whole interesting range: zero (the empty tail — a
    // null pointer and no buffer), one, three, and eight. Eight is the
    // load-bearing one: ten total slots is more than the
    // `RUNTIME_HELPER_MAX_ARGS`-slot block holds, so before the header
    // convention this call could not be encoded at all.
    for tail in [0usize, 1, 3, 8] {
        let mssa = variadic_call_mssa(tail);
        let cl = cl_helper_lowering(&mssa);
        let ll = ll_helper_lowering(&mssa);

        assert!(
            cl.imports("jx_rt_call"),
            "tail {tail}: cranelift must reach the shim, got {:?}",
            cl.undefined
        );
        assert!(
            ll.imports("jx_rt_call"),
            "tail {tail}: llvm must reach the shim, got {:?}",
            ll.undefined
        );

        // The same frame allocations are rooted: the argument block always,
        // the tail buffer exactly when there is one.
        assert_eq!(
            cl.synthetic_roots, ll.synthetic_roots,
            "tail {tail}: both backends must root the same frame allocations"
        );
        assert!(
            cl.synthetic_roots.contains(&HELPER_BLOCK_ROOT.0),
            "tail {tail}: the argument block must be a precise root, got {:?}",
            cl.synthetic_roots
        );
        assert_eq!(
            cl.synthetic_roots.contains(&HELPER_TAIL_ROOT.0),
            tail > 0,
            "tail {tail}: the tail buffer is a root exactly when it exists, got {:?}",
            cl.synthetic_roots
        );

        // And the same live values are covered: the MSSA values plus the
        // synthetic roots, so neither backend's map is short an entry.
        assert_eq!(
            cl.root_count, ll.root_count,
            "tail {tail}: both backends must cover the same live values"
        );

        assert!(
            cl.text_bytes > 0 && ll.text_bytes > 0,
            "tail {tail}: both backends must emit code"
        );
    }
}

#[test]
fn both_backends_decline_the_same_malformed_helper_calls() {
    // A malformed unit is one the wire encoding cannot describe. Both
    // backends read the same `helper_wire_arity`, so the refusals match word
    // for word — which is what makes admission parity a property of the
    // shared table rather than of two independent checks that happen to
    // agree today.
    let cases: Vec<(&str, MssaFunction)> = vec![
        ("short call", short_call_mssa()),
        ("too wide for a fixed helper", too_wide_for_fixed_helper_mssa()),
        ("unpinned encoding", unpinned_helper_mssa()),
        ("unknown dispatch id", unknown_helper_mssa()),
    ];
    for (name, mssa) in cases {
        let cl = CraneliftBuilder::new("jx_cl_helper").build_function(&mssa);
        let context = inkwell::context::Context::create();
        let ll = LlvmBuilder::new(&context, "jx_llvm_helper").build_function(&mssa);
        match (cl, ll) {
            (Err(cl_err), Err(ll_err)) => assert_eq!(
                cl_err, ll_err,
                "{name}: both backends must decline with the same message"
            ),
            (Ok(_), Ok(_)) => panic!("{name}: both backends must decline"),
            (cl, ll) => panic!("{name}: the backends diverged: cl={cl:?} ll={ll:?}"),
        }
    }
}

#[test]
fn the_variadic_shape_is_reported_for_both_backends() {
    // The M3 gate measures compile time and native code size for every shape
    // it admits, and a variadic helper call is a shape: the zeroed block, the
    // fixed-slot stores, the tail buffer and the header are all code the
    // recordless fallback does not emit. Measuring only the arithmetic shapes
    // would leave the call path unmeasured.
    let mssa = variadic_call_mssa(3);

    let started = std::time::Instant::now();
    let cl = cl_helper_lowering(&mssa);
    let cl_secs = started.elapsed().as_secs_f64();

    let started = std::time::Instant::now();
    let ll = ll_helper_lowering(&mssa);
    let llvm_secs = started.elapsed().as_secs_f64();

    report(
        "variadic-call",
        &Report { cl_secs, llvm_secs, cl_bytes: cl.text_bytes, llvm_bytes: ll.text_bytes },
    );
    assert!(
        cl.text_bytes > 0 && ll.text_bytes > 0,
        "variadic-call: both backends must emit code"
    );
    assert!(
        cl.text_bytes <= ll.text_bytes * 8 + 512,
        "variadic-call: cranelift code {}B is pathologically larger than LLVM's {}B",
        cl.text_bytes,
        ll.text_bytes
    );
}

// ---------------------------------------------------------------------------
// I8 → I64 / I8 → I32 zero-extension — the `d + (d == 0)` zero-guard shape
//
// The scalar bridge's division zero-guard (`lower/ast_to_ssa.rs`) feeds an
// I8 comparison result into an integer add, so the backends must widen the
// boolean word exactly. Every I8 the MSSA admits is 0/1 (`ICmp`/`FCmp`
// results, `Const{Bool}`, `lower_cond_to_bool`'s flag), so the widening is
// a zero-extend in both backends — and the two backends must agree with
// each other and with the reference bit for bit.
// ---------------------------------------------------------------------------

/// The nbody block-44 shape: `f(x: i64) -> i64 { x + (x == 0) }` — ICmp → I8,
/// Convert I8→I64, Add.
fn i8_zext_zero_guard_mssa() -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    f.params.push((MValueId(0), MType::I64));
    let b0 = f.entry;
    f.add_inst_at(b0, MInstId(10), MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    f.add_inst_at(
        b0,
        MInstId(11),
        MOp::ICmp { op: CmpOp::Eq, ty: MType::I64, a: MValueId(0), b: MValueId(10) },
        MType::I8,
    );
    f.add_inst_at(
        b0,
        MInstId(12),
        MOp::Convert { from: MType::I8, to: MType::I64, val: MValueId(11), js_to_int32: false },
        MType::I64,
    );
    f.add_inst_at(
        b0,
        MInstId(13),
        MOp::Add { ty: MType::I64, a: MValueId(0), b: MValueId(12) },
        MType::I64,
    );
    f.add_inst_at(b0, MInstId(14), MOp::Ret { val: Some(MValueId(13)) }, MType::Void);
    f
}

/// `f(x: i64) -> i32 { 40 + (x == 0) }` — the I8 → I32 arm.
fn i8_zext_i32_mssa() -> MssaFunction {
    let mut f = MssaFunction::new(MType::I32);
    f.params.push((MValueId(0), MType::I64));
    let b0 = f.entry;
    f.add_inst_at(b0, MInstId(10), MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    f.add_inst_at(b0, MInstId(11), MOp::Const { ty: MType::I32, imm: ConstImm::Int(40) }, MType::I32);
    f.add_inst_at(
        b0,
        MInstId(12),
        MOp::ICmp { op: CmpOp::Eq, ty: MType::I64, a: MValueId(0), b: MValueId(10) },
        MType::I8,
    );
    f.add_inst_at(
        b0,
        MInstId(13),
        MOp::Convert { from: MType::I8, to: MType::I32, val: MValueId(12), js_to_int32: false },
        MType::I32,
    );
    f.add_inst_at(
        b0,
        MInstId(14),
        MOp::Add { ty: MType::I32, a: MValueId(11), b: MValueId(13) },
        MType::I32,
    );
    f.add_inst_at(b0, MInstId(15), MOp::Ret { val: Some(MValueId(14)) }, MType::Void);
    f
}

#[test]
fn i8_zext_matches_llvm() {
    // The zero-guard shape through both backends: identical MSSA, identical
    // JX ABI, bit-exact agreement with each other and with the reference.
    let mssa = i8_zext_zero_guard_mssa();
    both_backends("i8-zext-guard", &mssa, 230);
    let cl = cranelift_common::compile(&mssa, CraneliftOptLevel::Aggressive).expect("cl");
    let (lv, loff, ..) = compile_llvm(&mssa, "jx-diff-i8-zext-run", 231);
    let kc: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(cl.entry_ptr()) };
    let kl: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(lv.code_ptr.add(loff)) };
    for x in [0i64, 1, -1, 2, -2, 41, -41, i64::MIN, i64::MAX, 1 << 40, -(1 << 40)] {
        let want = x + (x == 0) as i64;
        assert_eq!(kc(x), kl(x), "i8-zext-guard x={x}: cranelift != llvm");
        assert_eq!(kc(x), want, "i8-zext-guard x={x}: wrong value");
    }

    // The I8 → I32 arm, same discipline.
    let mssa = i8_zext_i32_mssa();
    both_backends("i8-zext-i32", &mssa, 232);
    let cl = cranelift_common::compile(&mssa, CraneliftOptLevel::Aggressive).expect("cl");
    let (lv, loff, ..) = compile_llvm(&mssa, "jx-diff-i8-zext-i32-run", 233);
    let kc: extern "C" fn(i64) -> i32 = unsafe { std::mem::transmute(cl.entry_ptr()) };
    let kl: extern "C" fn(i64) -> i32 = unsafe { std::mem::transmute(lv.code_ptr.add(loff)) };
    for x in [0i64, 1, -1, 12345, i64::MIN, i64::MAX] {
        let want = 40 + (x == 0) as i32;
        assert_eq!(kc(x), kl(x), "i8-zext-i32 x={x}: cranelift != llvm");
        assert_eq!(kc(x), want, "i8-zext-i32 x={x}: wrong value");
    }
}

#[test]
fn both_backends_decline_the_same_unadmitted_i8_conversions() {
    // The two zext arms are the ONLY I8 conversions either backend admits.
    // Everything else — cross-class (I8 ↔ F64) and unadmitted narrowings or
    // widenings outside the pair — must be refused. A bitcast there would be
    // ill-formed (differing bit widths), not a value-preserving rewrite, so
    // declining is the sound answer: the unit falls back to the JX-VM. Both
    // backends run their own verifier over the built function (the LLVM
    // pipeline's `module.verify()`, Cranelift's `verify_with`), so the
    // refusal is measured where the invalid IR would be caught.
    let cases: Vec<(&str, MType, MType, MType)> = vec![
        ("I8 -> F64 (cross-class)", MType::I8, MType::F64, MType::I64),
        ("F64 -> I8 (cross-class)", MType::F64, MType::I8, MType::F64),
        ("I64 -> I8 (unadmitted narrowing)", MType::I64, MType::I8, MType::I64),
        ("I8 -> I16 (outside the admitted pair)", MType::I8, MType::I16, MType::I64),
    ];
    for (name, from, to, pty) in cases {
        let mut mssa = MssaFunction::new(to);
        mssa.params.push((MValueId(0), pty));
        let b0 = mssa.entry;
        // The input carries the declared `from` type: an I8 input is a
        // comparison result over the I64 parameter, anything else is the
        // parameter itself. A refusal is then the conversion's own, and the
        // ill-formed bitcast is an instruction the verifier rejects rather
        // than a constant expression it may accept.
        let input = if from == MType::I8 {
            mssa.add_inst_at(b0, MInstId(10), MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
            mssa.add_inst_at(
                b0,
                MInstId(11),
                MOp::ICmp { op: CmpOp::Eq, ty: MType::I64, a: MValueId(0), b: MValueId(10) },
                MType::I8,
            );
            MValueId(11)
        } else {
            MValueId(0)
        };
        mssa.add_inst_at(
            b0,
            MInstId(12),
            MOp::Convert { from, to, val: input, js_to_int32: false },
            to,
        );
        mssa.add_inst_at(b0, MInstId(13), MOp::Ret { val: Some(MValueId(12)) }, MType::Void);
        // Full pipelines on both sides: each runs its backend's verifier.
        let cl = cranelift_common::compile(&mssa, CraneliftOptLevel::None);
        // LLVM: build, then run the pipeline — `LlvmPipeline::run` verifies
        // the module, so an ill-formed bitcast is an Err there rather than
        // emitted machine code.
        let context = inkwell::context::Context::create();
        let mut ll_builder = LlvmBuilder::new(&context, "jx_llvm_i8_decline");
        let ll_declined = match ll_builder.build_function(&mssa) {
            Err(_) => true,
            Ok(_) => {
                let triple = inkwell::targets::TargetMachine::get_default_triple();
                let triple_str = triple.as_str().to_str().unwrap().to_string();
                match LlvmPipeline::new(OptimizationLevel::Aggressive, &triple_str) {
                    Err(_) => true,
                    Ok(pipeline) => pipeline.run(ll_builder.module()).is_err(),
                }
            }
        };
        assert!(
            cl.is_err(),
            "{name}: cranelift must decline, got Ok"
        );
        assert!(ll_declined, "{name}: llvm must decline, got Ok");
    }
}