//! Cranelift backend, the stack-buffer protocol: `Alloc` / `Gep` / `Load` /
//! `Store` — the raw element ops the Metal scalar bridge emits for an array
//! literal (FINAL.md §18 P5 "Cranelift parity"; the M3 buffer admission).
//!
//! The bridge's element addresses are `Gep`s and its element accesses are
//! fixed-offset raw loads/stores whose `offset` is an **element index**: a
//! literal element store carries `k = (byte_offset - 8) / 8` (the producer
//! rejects anything that is not element-aligned, and anything with
//! `k >= count`), and a `Gep`-addressed access carries `0`. The LLVM backend
//! scales that index by `sizeof(ty)` inside its `build_gep`; Cranelift has no
//! `gep`, so its `Offset32` operand has to be scaled by hand.
//!
//! Reading the index as a byte count instead lands every element of a literal
//! buffer in its first `count` bytes and leaves the rest of the stack slot
//! uninitialized: `spectral` answered `Infinity` where the checksum is `0`,
//! because `u`/`v` read back uninitialized frame memory as doubles. These
//! tests pin the corrected lowering on both backends from the *same*
//! `MssaFunction`:
//!
//! 1. **packed-double loop copy** — a literal `f64` buffer copied element by
//!    element through `Gep` + `Load` / `Gep` + `Store`, read back at every
//!    index, bit-exact including `±0`, `±Infinity` and NaN payloads.
//! 2. **packed-smi odometer** — an `i64` buffer (8-byte elements) whose every
//!    element advances once per outer iteration, read back at every index.
//! 3. **in-loop store** — a read-modify-write `a[i] = a[i] * 2 + i` whose
//!    store address is a `Gep` off the loop index.
//! 4. **folded literal readback** — a read-only literal long enough for the
//!    LLVM backend's literal fold (≥ 16 elements): LLVM answers from one
//!    static image, Cranelift from the unfolded element stores, and the two
//!    must agree bit for bit.
//!
//! Shapes 1–3 open with a sentinel pass that writes a distinctive value to
//! every element, so a mis-scaled offset reads a *known-wrong* value rather
//! than whatever the frame happened to hold: the regression is structural,
//! not probabilistic.
//!
//! Feature-gated on BOTH backends: a differential test that only has one side
//! is not a differential test.

#![cfg(all(feature = "llvm-backend", feature = "cranelift-backend"))]

mod cranelift_common;

use cranelift_common::Compiled;
use jx_ir::artifact::cache::ArtifactCache;
use jx_ir::artifact::format::{InstalledVariant, NativeVariant, StackMap, TargetFeatures, UnwindInfo};
use jx_ir::artifact::install::install_native_variant;
use jx_ir::backend::cranelift::pipeline::{CraneliftOptLevel, CraneliftPipeline};
use jx_ir::backend::cranelift::CraneliftBuilder;
use jx_ir::backend::llvm::{
    link_text_image, LlvmBuilder, LlvmEmitter, LlvmPipeline, OptimizationLevel,
};
use jx_ir::backend::mssa::{CmpOp, ConstImm, MBlockId, MInstId, MOp, MType, MValueId, MssaFunction};
use jx_ir::ir::pcssa::ids::EdgeId;
use std::collections::{BTreeMap, HashMap};

// ---------------------------------------------------------------------------
// The shapes — identical MSSA fed to both backends.
// ---------------------------------------------------------------------------

/// Element count of the double shapes: large enough that a byte-scaled offset
/// reads past everything the literal stores wrote.
const DOUBLE_N: usize = 8;

/// The literal a packed-double buffer holds, with the C5 numeric corners:
/// signed zero, both infinities and two NaN payloads (a quiet one and a
/// signalling one). A copy must preserve every bit.
fn double_elems() -> [f64; DOUBLE_N] {
    [
        0.0,
        -0.0,
        1.5,
        -273.15,
        f64::INFINITY,
        -f64::INFINITY,
        f64::NAN,
        f64::from_bits(0x7ff0_0000_0000_0001), // signalling NaN, payload 1
    ]
}

/// The sentinel the opening pass writes: a normal double no element holds, so
/// a mis-scaled offset cannot read it back as a right answer.
const SENTINEL_F64: f64 = f64::from_bits(0x7fed_cb_a9_8765_4321);

/// `fn(k: i64) -> f64` — the spectral-norm buffer shape:
///   src = literal buffer (sentinel pass, then one constant store per element)
///   dst = fresh buffer
///   for i in 0..N: dst[i] = src[i]        (Gep + Load / Gep + Store)
///   return dst[k]
///
/// Block layout:
///   b0 entry:  allocs, loop constants; jump b1
///   b1 header: sentinel phi_i, icmp, br b2/b3
///   b2 body:   gep, store sentinel, i++, jump b1
///   b3 init:   N constant stores at element offsets 0..N; jump b4
///   b4 header: copy phi_i, icmp, br b5/b6
///   b5 body:   gep src, load, gep dst, store, i++, jump b4
///   b6 exit:   gep dst + k, load, ret
fn double_copy_mssa() -> MssaFunction {
    let elems = double_elems();
    let n = elems.len() as i64;
    let mut f = MssaFunction::new(MType::F64);
    f.params.push((MValueId(0), MType::I64)); // k
    let b0 = f.entry;
    let b1 = f.add_block();
    let b2 = f.add_block();
    let b3 = f.add_block();
    let b4 = f.add_block();
    let b5 = f.add_block();
    let b6 = f.add_block();

    // b0: two buffers, then the constants every loop shares.
    f.add_inst_at(b0, MInstId(10), MOp::Alloc { ty: MType::F64, count: elems.len() as u32 }, MType::Ptr); // src
    f.add_inst_at(b0, MInstId(11), MOp::Alloc { ty: MType::F64, count: elems.len() as u32 }, MType::Ptr); // dst
    f.add_inst_at(b0, MInstId(12), MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    f.add_inst_at(b0, MInstId(13), MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    f.add_inst_at(b0, MInstId(14), MOp::Const { ty: MType::I64, imm: ConstImm::Int(n) }, MType::I64);
    f.add_inst_at(
        b0,
        MInstId(15),
        MOp::Const { ty: MType::F64, imm: ConstImm::Float(SENTINEL_F64.to_bits()) },
        MType::F64,
    );
    f.add_inst_at(b0, MInstId(16), MOp::Jump { target: b1 }, MType::Void);

    // b1: sentinel loop header.
    let mut si = BTreeMap::new();
    si.insert(EdgeId(0), (b0, MValueId(12)));
    si.insert(EdgeId(1), (b2, MValueId(25)));
    f.add_inst_at(b1, MInstId(20), MOp::Phi { block: b1, operands: si }, MType::I64);
    f.add_inst_at(
        b1,
        MInstId(21),
        MOp::ICmp { op: CmpOp::Lt, ty: MType::I64, a: MValueId(20), b: MValueId(14) },
        MType::I8,
    );
    f.add_inst_at(b1, MInstId(22), MOp::Br { cond: MValueId(21), then: b2, els: b3 }, MType::Void);

    // b2: sentinel body — src[i] = SENTINEL through a Gep.
    f.add_inst_at(b2, MInstId(23), MOp::Gep { ty: MType::F64, base: MValueId(10), index: MValueId(20) }, MType::Ptr);
    f.add_inst_at(b2, MInstId(24), MOp::Store { ty: MType::F64, addr: MValueId(23), offset: 0, val: MValueId(15) }, MType::Void);
    f.add_inst_at(b2, MInstId(25), MOp::Add { ty: MType::I64, a: MValueId(20), b: MValueId(13) }, MType::I64);
    f.add_inst_at(b2, MInstId(26), MOp::Jump { target: b1 }, MType::Void);

    // b3: the literal — one constant store per element, offsets 0..N. These
    // are the instructions whose offset is an element index.
    for (k, &e) in elems.iter().enumerate() {
        let c = 30 + 2 * k as u32;
        f.add_inst_at(b3, MInstId(c), MOp::Const { ty: MType::F64, imm: ConstImm::Float(e.to_bits()) }, MType::F64);
        f.add_inst_at(
            b3,
            MInstId(c + 1),
            MOp::Store { ty: MType::F64, addr: MValueId(10), offset: k as i64, val: MValueId(c) },
            MType::Void,
        );
    }
    f.add_inst_at(b3, MInstId(101), MOp::Jump { target: b4 }, MType::Void);

    // b4: copy loop header.
    let mut ci = BTreeMap::new();
    ci.insert(EdgeId(0), (b3, MValueId(12)));
    ci.insert(EdgeId(1), (b5, MValueId(117)));
    f.add_inst_at(b4, MInstId(110), MOp::Phi { block: b4, operands: ci }, MType::I64);
    f.add_inst_at(
        b4,
        MInstId(111),
        MOp::ICmp { op: CmpOp::Lt, ty: MType::I64, a: MValueId(110), b: MValueId(14) },
        MType::I8,
    );
    f.add_inst_at(b4, MInstId(112), MOp::Br { cond: MValueId(111), then: b5, els: b6 }, MType::Void);

    // b5: copy body — dst[i] = src[i].
    f.add_inst_at(b5, MInstId(113), MOp::Gep { ty: MType::F64, base: MValueId(10), index: MValueId(110) }, MType::Ptr);
    f.add_inst_at(b5, MInstId(114), MOp::Load { ty: MType::F64, addr: MValueId(113), offset: 0 }, MType::F64);
    f.add_inst_at(b5, MInstId(115), MOp::Gep { ty: MType::F64, base: MValueId(11), index: MValueId(110) }, MType::Ptr);
    f.add_inst_at(b5, MInstId(116), MOp::Store { ty: MType::F64, addr: MValueId(115), offset: 0, val: MValueId(114) }, MType::Void);
    f.add_inst_at(b5, MInstId(117), MOp::Add { ty: MType::I64, a: MValueId(110), b: MValueId(13) }, MType::I64);
    f.add_inst_at(b5, MInstId(118), MOp::Jump { target: b4 }, MType::Void);

    // b6: read back dst[k] through a Gep off the parameter.
    f.add_inst_at(b6, MInstId(119), MOp::Gep { ty: MType::F64, base: MValueId(11), index: MValueId(0) }, MType::Ptr);
    f.add_inst_at(b6, MInstId(120), MOp::Load { ty: MType::F64, addr: MValueId(119), offset: 0 }, MType::F64);
    f.add_inst_at(b6, MInstId(121), MOp::Ret { val: Some(MValueId(120)) }, MType::Void);
    f
}

/// Element count of the smi shape.
const SMI_N: usize = 6;

/// The literal the packed-smi buffer holds: distinctive words, one of them
/// wider than 32 bits so an i64 slot is actually exercised.
fn smi_init() -> [i64; SMI_N] {
    [1003, -57, 0, 1 << 40, -7, 12345]
}

/// The sentinel the smi shape's opening pass writes.
const SENTINEL_I64: i64 = -0x0bad_f00d;

/// `fn(iters: i64, k: i64) -> i64` — the packed-smi odometer:
///   a = literal i64 buffer (sentinel pass, then one constant store per element)
///   repeat `iters` times: for j in 0..N: a[j] = a[j] + 1
///   return a[k]
///
/// Every element is a counter that advances once per outer iteration — the
/// packed-smi counterpart of the double copy above, and the shape whose
/// element-offset init stores an i64 slot sizes at 8 bytes each.
///
/// Block layout:
///   b0 entry:  alloc, constants; jump b1
///   b1 header: sentinel phi_i, icmp, br b2/b3
///   b2 body:   gep, store sentinel, i++, jump b1
///   b3 init:   N constant stores at element offsets 0..N; jump b4
///   b4 header: outer phi_it, icmp it < iters, br b5/b8
///   b5 header: inner phi_j, icmp j < N, br b6/b7
///   b6 body:   gep, load, add 1, store, j++, jump b5
///   b7 done:   it++, jump b4
///   b8 exit:   gep a + k, load, ret
fn smi_odometer_mssa() -> MssaFunction {
    let init = smi_init();
    let n = init.len() as i64;
    let mut f = MssaFunction::new(MType::I64);
    f.params.push((MValueId(0), MType::I64)); // iters
    f.params.push((MValueId(1), MType::I64)); // k
    let b0 = f.entry;
    let b1 = f.add_block();
    let b2 = f.add_block();
    let b3 = f.add_block();
    let b4 = f.add_block();
    let b5 = f.add_block();
    let b6 = f.add_block();
    let b7 = f.add_block();
    let b8 = f.add_block();

    // b0: the buffer and the shared constants (zero, one, N, sentinel).
    f.add_inst_at(b0, MInstId(10), MOp::Alloc { ty: MType::I64, count: init.len() as u32 }, MType::Ptr);
    f.add_inst_at(b0, MInstId(12), MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    f.add_inst_at(b0, MInstId(13), MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    f.add_inst_at(b0, MInstId(14), MOp::Const { ty: MType::I64, imm: ConstImm::Int(n) }, MType::I64);
    f.add_inst_at(b0, MInstId(15), MOp::Const { ty: MType::I64, imm: ConstImm::Int(SENTINEL_I64) }, MType::I64);
    f.add_inst_at(b0, MInstId(16), MOp::Jump { target: b1 }, MType::Void);

    // b1/b2: the sentinel pass.
    let mut si = BTreeMap::new();
    si.insert(EdgeId(0), (b0, MValueId(12)));
    si.insert(EdgeId(1), (b2, MValueId(25)));
    f.add_inst_at(b1, MInstId(20), MOp::Phi { block: b1, operands: si }, MType::I64);
    f.add_inst_at(
        b1,
        MInstId(21),
        MOp::ICmp { op: CmpOp::Lt, ty: MType::I64, a: MValueId(20), b: MValueId(14) },
        MType::I8,
    );
    f.add_inst_at(b1, MInstId(22), MOp::Br { cond: MValueId(21), then: b2, els: b3 }, MType::Void);
    f.add_inst_at(b2, MInstId(23), MOp::Gep { ty: MType::I64, base: MValueId(10), index: MValueId(20) }, MType::Ptr);
    f.add_inst_at(b2, MInstId(24), MOp::Store { ty: MType::I64, addr: MValueId(23), offset: 0, val: MValueId(15) }, MType::Void);
    f.add_inst_at(b2, MInstId(25), MOp::Add { ty: MType::I64, a: MValueId(20), b: MValueId(13) }, MType::I64);
    f.add_inst_at(b2, MInstId(26), MOp::Jump { target: b1 }, MType::Void);

    // b3: the literal — one constant store per element, offsets 0..N.
    for (j, &v) in init.iter().enumerate() {
        let c = 30 + 2 * j as u32;
        f.add_inst_at(b3, MInstId(c), MOp::Const { ty: MType::I64, imm: ConstImm::Int(v) }, MType::I64);
        f.add_inst_at(
            b3,
            MInstId(c + 1),
            MOp::Store { ty: MType::I64, addr: MValueId(10), offset: j as i64, val: MValueId(c) },
            MType::Void,
        );
    }
    f.add_inst_at(b3, MInstId(103), MOp::Jump { target: b4 }, MType::Void);

    // b4: outer header.
    let mut it = BTreeMap::new();
    it.insert(EdgeId(0), (b3, MValueId(12)));
    it.insert(EdgeId(1), (b7, MValueId(124)));
    f.add_inst_at(b4, MInstId(110), MOp::Phi { block: b4, operands: it }, MType::I64);
    f.add_inst_at(
        b4,
        MInstId(111),
        MOp::ICmp { op: CmpOp::Lt, ty: MType::I64, a: MValueId(110), b: MValueId(0) },
        MType::I8,
    );
    f.add_inst_at(b4, MInstId(112), MOp::Br { cond: MValueId(111), then: b5, els: b8 }, MType::Void);

    // b5: inner header.
    let mut jm = BTreeMap::new();
    jm.insert(EdgeId(0), (b4, MValueId(12)));
    jm.insert(EdgeId(1), (b6, MValueId(134)));
    f.add_inst_at(b5, MInstId(120), MOp::Phi { block: b5, operands: jm }, MType::I64);
    f.add_inst_at(
        b5,
        MInstId(121),
        MOp::ICmp { op: CmpOp::Lt, ty: MType::I64, a: MValueId(120), b: MValueId(14) },
        MType::I8,
    );
    f.add_inst_at(b5, MInstId(122), MOp::Br { cond: MValueId(121), then: b6, els: b7 }, MType::Void);

    // b6: inner body — a[j] = a[j] + 1.
    f.add_inst_at(b6, MInstId(130), MOp::Gep { ty: MType::I64, base: MValueId(10), index: MValueId(120) }, MType::Ptr);
    f.add_inst_at(b6, MInstId(131), MOp::Load { ty: MType::I64, addr: MValueId(130), offset: 0 }, MType::I64);
    f.add_inst_at(b6, MInstId(132), MOp::Add { ty: MType::I64, a: MValueId(131), b: MValueId(13) }, MType::I64);
    f.add_inst_at(b6, MInstId(133), MOp::Store { ty: MType::I64, addr: MValueId(130), offset: 0, val: MValueId(132) }, MType::Void);
    f.add_inst_at(b6, MInstId(134), MOp::Add { ty: MType::I64, a: MValueId(120), b: MValueId(13) }, MType::I64);
    f.add_inst_at(b6, MInstId(135), MOp::Jump { target: b5 }, MType::Void);

    // b7: outer increment.
    f.add_inst_at(b7, MInstId(124), MOp::Add { ty: MType::I64, a: MValueId(110), b: MValueId(13) }, MType::I64);
    f.add_inst_at(b7, MInstId(125), MOp::Jump { target: b4 }, MType::Void);

    // b8: read back a[k].
    f.add_inst_at(b8, MInstId(140), MOp::Gep { ty: MType::I64, base: MValueId(10), index: MValueId(1) }, MType::Ptr);
    f.add_inst_at(b8, MInstId(141), MOp::Load { ty: MType::I64, addr: MValueId(140), offset: 0 }, MType::I64);
    f.add_inst_at(b8, MInstId(142), MOp::Ret { val: Some(MValueId(141)) }, MType::Void);
    f
}

/// The literal the in-loop-store shape begins with: plain doubles (the loop
/// arithmetic below is checked bit-exactly, so no NaN payloads here — those
/// live in the pure-copy shape).
fn fill_init() -> [f64; DOUBLE_N] {
    [0.5, -0.0, 3.25, -7.5, 1e300, -1e-300, 0.0, 2.0]
}

/// `fn(k: i64) -> f64` — the in-loop store:
///   a = literal f64 buffer (sentinel pass, then one constant store per element)
///   for i in 0..N: a[i] = a[i] * 2.0 + (i as f64)   (Gep load, Gep store)
///   return a[k]
///
/// The store address is a `Gep` off the loop index — what an in-loop
/// `a[i] = x` lowers to once the grow arm behind it has retired itself.
fn in_loop_store_mssa() -> MssaFunction {
    let init = fill_init();
    let n = init.len() as i64;
    let mut f = MssaFunction::new(MType::F64);
    f.params.push((MValueId(0), MType::I64)); // k
    let b0 = f.entry;
    let b1 = f.add_block();
    let b2 = f.add_block();
    let b3 = f.add_block();
    let b4 = f.add_block();
    let b5 = f.add_block();
    let b6 = f.add_block();

    // b0: the buffer and the shared constants.
    f.add_inst_at(b0, MInstId(10), MOp::Alloc { ty: MType::F64, count: init.len() as u32 }, MType::Ptr);
    f.add_inst_at(b0, MInstId(12), MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    f.add_inst_at(b0, MInstId(13), MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    f.add_inst_at(b0, MInstId(14), MOp::Const { ty: MType::I64, imm: ConstImm::Int(n) }, MType::I64);
    f.add_inst_at(
        b0,
        MInstId(15),
        MOp::Const { ty: MType::F64, imm: ConstImm::Float(SENTINEL_F64.to_bits()) },
        MType::F64,
    );
    f.add_inst_at(b0, MInstId(16), MOp::Const { ty: MType::F64, imm: ConstImm::Float(2.0f64.to_bits()) }, MType::F64);
    f.add_inst_at(b0, MInstId(17), MOp::Jump { target: b1 }, MType::Void);

    // b1/b2: the sentinel pass.
    let mut si = BTreeMap::new();
    si.insert(EdgeId(0), (b0, MValueId(12)));
    si.insert(EdgeId(1), (b2, MValueId(25)));
    f.add_inst_at(b1, MInstId(20), MOp::Phi { block: b1, operands: si }, MType::I64);
    f.add_inst_at(
        b1,
        MInstId(21),
        MOp::ICmp { op: CmpOp::Lt, ty: MType::I64, a: MValueId(20), b: MValueId(14) },
        MType::I8,
    );
    f.add_inst_at(b1, MInstId(22), MOp::Br { cond: MValueId(21), then: b2, els: b3 }, MType::Void);
    f.add_inst_at(b2, MInstId(23), MOp::Gep { ty: MType::F64, base: MValueId(10), index: MValueId(20) }, MType::Ptr);
    f.add_inst_at(b2, MInstId(24), MOp::Store { ty: MType::F64, addr: MValueId(23), offset: 0, val: MValueId(15) }, MType::Void);
    f.add_inst_at(b2, MInstId(25), MOp::Add { ty: MType::I64, a: MValueId(20), b: MValueId(13) }, MType::I64);
    f.add_inst_at(b2, MInstId(26), MOp::Jump { target: b1 }, MType::Void);

    // b3: the literal — one constant store per element, offsets 0..N.
    for (k, &e) in init.iter().enumerate() {
        let c = 30 + 2 * k as u32;
        f.add_inst_at(b3, MInstId(c), MOp::Const { ty: MType::F64, imm: ConstImm::Float(e.to_bits()) }, MType::F64);
        f.add_inst_at(
            b3,
            MInstId(c + 1),
            MOp::Store { ty: MType::F64, addr: MValueId(10), offset: k as i64, val: MValueId(c) },
            MType::Void,
        );
    }
    f.add_inst_at(b3, MInstId(101), MOp::Jump { target: b4 }, MType::Void);

    // b4: fill loop header.
    let mut ci = BTreeMap::new();
    ci.insert(EdgeId(0), (b3, MValueId(12)));
    ci.insert(EdgeId(1), (b5, MValueId(119)));
    f.add_inst_at(b4, MInstId(110), MOp::Phi { block: b4, operands: ci }, MType::I64);
    f.add_inst_at(
        b4,
        MInstId(111),
        MOp::ICmp { op: CmpOp::Lt, ty: MType::I64, a: MValueId(110), b: MValueId(14) },
        MType::I8,
    );
    f.add_inst_at(b4, MInstId(112), MOp::Br { cond: MValueId(111), then: b5, els: b6 }, MType::Void);

    // b5: fill body — a[i] = a[i] * 2.0 + (i as f64).
    f.add_inst_at(b5, MInstId(113), MOp::Gep { ty: MType::F64, base: MValueId(10), index: MValueId(110) }, MType::Ptr);
    f.add_inst_at(b5, MInstId(114), MOp::Load { ty: MType::F64, addr: MValueId(113), offset: 0 }, MType::F64);
    f.add_inst_at(
        b5,
        MInstId(115),
        MOp::Convert { from: MType::I64, to: MType::F64, val: MValueId(110), js_to_int32: false },
        MType::F64,
    );
    f.add_inst_at(b5, MInstId(116), MOp::FMul { ty: MType::F64, a: MValueId(114), b: MValueId(16) }, MType::F64);
    f.add_inst_at(b5, MInstId(117), MOp::FAdd { ty: MType::F64, a: MValueId(116), b: MValueId(115) }, MType::F64);
    f.add_inst_at(b5, MInstId(118), MOp::Store { ty: MType::F64, addr: MValueId(113), offset: 0, val: MValueId(117) }, MType::Void);
    f.add_inst_at(b5, MInstId(119), MOp::Add { ty: MType::I64, a: MValueId(110), b: MValueId(13) }, MType::I64);
    f.add_inst_at(b5, MInstId(120), MOp::Jump { target: b4 }, MType::Void);

    // b6: read back a[k].
    f.add_inst_at(b6, MInstId(121), MOp::Gep { ty: MType::F64, base: MValueId(10), index: MValueId(0) }, MType::Ptr);
    f.add_inst_at(b6, MInstId(122), MOp::Load { ty: MType::F64, addr: MValueId(121), offset: 0 }, MType::F64);
    f.add_inst_at(b6, MInstId(123), MOp::Ret { val: Some(MValueId(122)) }, MType::Void);
    f
}

/// Element count of the folded-literal shape: the LLVM backend folds a
/// read-only literal of at least 16 elements into one static image, so this
/// shape answers from rodata on LLVM and from the unfolded element stores on
/// Cranelift.
const FOLD_N: usize = 20;

/// The read-only literal: the C5 corners first, then plain doubles.
fn fold_elems() -> Vec<f64> {
    (0..FOLD_N)
        .map(|i| match i {
            0 => 0.0,
            1 => -0.0,
            2 => f64::INFINITY,
            3 => -f64::INFINITY,
            4 => f64::NAN,
            5 => f64::from_bits(0x7ff0_0000_0000_0001), // signalling NaN, payload 1
            6 => f64::from_bits(0x7ff8_0000_dead_beef), // quiet NaN, payload 0xdeadbeef
            _ => (i as f64) * 1.25 - 3.0,
        })
        .collect()
}

/// `fn(k: i64) -> f64` — a read-only literal, the shape the LLVM backend's
/// literal fold admits: the `Alloc` sits in the entry block, the `count`
/// constant stores follow it contiguously with offsets `0..count` in order,
/// and every other use of the buffer is a read.
///
///   b0 entry: alloc; N const/store pairs; jump b1
///   b1 exit:  gep a + k, load, ret
fn folded_literal_mssa() -> MssaFunction {
    let elems = fold_elems();
    let mut f = MssaFunction::new(MType::F64);
    f.params.push((MValueId(0), MType::I64)); // k
    let b0 = f.entry;
    let b1 = f.add_block();
    f.add_inst_at(b0, MInstId(10), MOp::Alloc { ty: MType::F64, count: elems.len() as u32 }, MType::Ptr);
    for (k, &e) in elems.iter().enumerate() {
        let c = 20 + 2 * k as u32;
        f.add_inst_at(b0, MInstId(c), MOp::Const { ty: MType::F64, imm: ConstImm::Float(e.to_bits()) }, MType::F64);
        f.add_inst_at(
            b0,
            MInstId(c + 1),
            MOp::Store { ty: MType::F64, addr: MValueId(10), offset: k as i64, val: MValueId(c) },
            MType::Void,
        );
    }
    f.add_inst_at(b0, MInstId(100), MOp::Jump { target: b1 }, MType::Void);
    f.add_inst_at(b1, MInstId(110), MOp::Gep { ty: MType::F64, base: MValueId(10), index: MValueId(0) }, MType::Ptr);
    f.add_inst_at(b1, MInstId(111), MOp::Load { ty: MType::F64, addr: MValueId(110), offset: 0 }, MType::F64);
    f.add_inst_at(b1, MInstId(112), MOp::Ret { val: Some(MValueId(111)) }, MType::Void);
    f
}

// ---------------------------------------------------------------------------
// Harness: one MSSA, both backends, bit-exact.
// ---------------------------------------------------------------------------

/// One shape compiled through both backends, ready to call.
struct Both {
    cl: Compiled,
    llvm: InstalledVariant,
    llvm_entry: usize,
}

/// Compile one MSSA through LLVM and install it — the differential's other
/// side, matched to `cranelift_common::compile`.
fn compile_llvm(mssa: &MssaFunction, tag: &str, func_id: u32) -> (InstalledVariant, usize) {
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
    let dir = std::env::temp_dir().join(format!("{tag}-buf-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cache = ArtifactCache::new(dir).unwrap();
    let installed = install_native_variant(&variant, &cache).expect("install");
    (installed, linked.entry as usize)
}

fn compile_both(mssa: &MssaFunction, tag: &str) -> Both {
    // Admission first, exactly as the other suites do: the Cranelift verifier
    // runs on the built function and the C4 machine-map check runs against the
    // MSSA. Neither is weakened for this shape.
    let mut builder = CraneliftBuilder::new("jx_cl_buf");
    builder.build_function(mssa).expect("cranelift IR build");
    let pipeline = CraneliftPipeline::new(CraneliftOptLevel::Aggressive).expect("pipeline");
    let isa = pipeline.isa().expect("host ISA");
    builder.verify_with(&*isa).expect("cranelift verifier");
    builder.verify_machine_map_coverage(mssa).expect("C4 coverage");

    let cl = cranelift_common::compile(mssa, CraneliftOptLevel::Aggressive)
        .unwrap_or_else(|e| panic!("{tag}: cranelift compile failed: {e}"));
    let (llvm, llvm_entry) = compile_llvm(mssa, tag, 401);
    Both { cl, llvm, llvm_entry }
}

impl Both {
    /// `fn(i64) -> f64` through both backends, as raw bits.
    fn f64_at(&self, k: i64) -> (u64, u64) {
        let kc: extern "C" fn(i64) -> f64 = unsafe { std::mem::transmute(self.cl.entry_ptr()) };
        let kl: extern "C" fn(i64) -> f64 =
            unsafe { std::mem::transmute(self.llvm.code_ptr.add(self.llvm_entry)) };
        (kc(k).to_bits(), kl(k).to_bits())
    }

    /// `fn(i64, i64) -> i64` through both backends.
    fn i64_at(&self, a: i64, k: i64) -> (i64, i64) {
        let kc: extern "C" fn(i64, i64) -> i64 = unsafe { std::mem::transmute(self.cl.entry_ptr()) };
        let kl: extern "C" fn(i64, i64) -> i64 =
            unsafe { std::mem::transmute(self.llvm.code_ptr.add(self.llvm_entry)) };
        (kc(a, k), kl(a, k))
    }
}

/// The sentinel must differ from every element, or a mis-scaled offset could
/// read it back as a right answer and the shape would prove nothing.
fn assert_sentinel_is_distinct(elems: &[f64]) {
    for (k, &e) in elems.iter().enumerate() {
        assert_ne!(
            e.to_bits(),
            SENTINEL_F64.to_bits(),
            "element {k} collides with the sentinel"
        );
    }
}

// ---------------------------------------------------------------------------
// 1. Packed-double loop copy.
// ---------------------------------------------------------------------------

#[test]
fn packed_double_loop_copy_is_bit_exact_on_both_backends() {
    let elems = double_elems();
    assert_sentinel_is_distinct(&elems);
    let both = compile_both(&double_copy_mssa(), "jx-buf-copy");
    for k in 0..elems.len() as i64 {
        let (cl, ll) = both.f64_at(k);
        assert_eq!(cl, ll, "element {k}: cranelift {cl:#x} != llvm {ll:#x}");
        assert_eq!(
            cl,
            elems[k as usize].to_bits(),
            "element {k}: cranelift read {cl:#x}, want {:#x}",
            elems[k as usize].to_bits()
        );
    }
}

/// The copy loop must preserve the signed zeros and the NaN payloads, not
/// merely the numeric value: `dst[i] = src[i]` is a raw 64-bit move.
#[test]
fn packed_double_copy_preserves_signed_zero_and_nan_payloads() {
    let elems = double_elems();
    let both = compile_both(&double_copy_mssa(), "jx-buf-payload");
    // +0 and -0 differ in one bit; both NaNs differ from each other and from
    // the canonical NaN.
    assert_ne!(elems[0].to_bits(), elems[1].to_bits(), "+0 vs -0");
    assert_ne!(elems[6].to_bits(), elems[7].to_bits(), "quiet vs signalling NaN");
    for k in [0usize, 1, 4, 5, 6, 7] {
        let (cl, ll) = both.f64_at(k as i64);
        assert_eq!(cl, elems[k].to_bits(), "element {k} lost its payload: {cl:#x}");
        assert_eq!(cl, ll, "element {k}: backends disagree on the payload");
    }
}

// ---------------------------------------------------------------------------
// 2. Packed-smi odometer.
// ---------------------------------------------------------------------------

#[test]
fn packed_smi_odometer_is_bit_exact_on_both_backends() {
    let init = smi_init();
    assert!(init.iter().all(|&v| v != SENTINEL_I64), "init collides with the sentinel");
    let both = compile_both(&smi_odometer_mssa(), "jx-buf-odo");
    for &iters in &[0i64, 1, 2, 7, 100] {
        for k in 0..init.len() as i64 {
            let (cl, ll) = both.i64_at(iters, k);
            let want = init[k as usize].wrapping_add(iters);
            assert_eq!(cl, ll, "element {k} after {iters}: cranelift {cl} != llvm {ll}");
            assert_eq!(cl, want, "element {k} after {iters}: cranelift read {cl}, want {want}");
        }
    }
}

/// The i64 slot is 8 bytes wide: an element-offset store must scale by 8, and
/// the widest word in the literal proves the slot is not silently truncated.
#[test]
fn packed_smi_odometer_keeps_the_full_word() {
    let init = smi_init();
    let both = compile_both(&smi_odometer_mssa(), "jx-buf-wide");
    let wide = init.iter().position(|&v| v > i32::MAX as i64).expect("a wide word") as i64;
    let (cl, ll) = both.i64_at(0, wide);
    assert_eq!(cl, init[wide as usize], "the wide word must survive the round trip");
    assert_eq!(cl, ll, "backends disagree on the wide word");
}

// ---------------------------------------------------------------------------
// 3. In-loop store.
// ---------------------------------------------------------------------------

#[test]
fn in_loop_store_is_bit_exact_on_both_backends() {
    let init = fill_init();
    assert_sentinel_is_distinct(&init);
    let both = compile_both(&in_loop_store_mssa(), "jx-buf-fill");
    for k in 0..init.len() as i64 {
        let want = init[k as usize] * 2.0 + k as f64;
        let (cl, ll) = both.f64_at(k);
        assert_eq!(cl, ll, "element {k}: cranelift {cl:#x} != llvm {ll:#x}");
        assert_eq!(cl, want.to_bits(), "element {k}: read {cl:#x}, want {:#x}", want.to_bits());
    }
}

/// Signed zero through the loop arithmetic: `-0.0 * 2.0 + 1.0` is `1.0`, and
/// `0.0 * 2.0 + 0.0` is `+0.0` — the sign of a zero sum is part of C5.
#[test]
fn in_loop_store_keeps_signed_zero_arithmetic() {
    let both = compile_both(&in_loop_store_mssa(), "jx-buf-zero");
    let init = fill_init();
    // Element 1 is -0.0: -0.0 * 2.0 = -0.0, then -0.0 + 1.0 = 1.0.
    let (cl, ll) = both.f64_at(1);
    assert_eq!(cl, 1.0f64.to_bits(), "-0.0 * 2 + 1 must be +1.0");
    assert_eq!(cl, ll);
    // Element 6 is +0.0: +0.0 * 2.0 + 6.0 = 6.0.
    let (cl, ll) = both.f64_at(6);
    assert_eq!(cl, 6.0f64.to_bits());
    assert_eq!(cl, ll);
    assert_ne!(init[1].to_bits(), init[6].to_bits(), "the two zeros must differ");
}

// ---------------------------------------------------------------------------
// 4. Folded literal readback.
// ---------------------------------------------------------------------------

#[test]
fn folded_literal_readback_is_bit_exact_across_the_fold() {
    let elems = fold_elems();
    let both = compile_both(&folded_literal_mssa(), "jx-buf-fold");
    for k in 0..elems.len() as i64 {
        let (cl, ll) = both.f64_at(k);
        assert_eq!(cl, ll, "element {k}: cranelift {cl:#x} != llvm {ll:#x}");
        assert_eq!(
            cl,
            elems[k as usize].to_bits(),
            "element {k}: read {cl:#x}, want {:#x}",
            elems[k as usize].to_bits()
        );
    }
}

/// The folded image and the unfolded stores must agree on the NaN payloads
/// too: the fold rebuilds each element from the same bits, so a payload that
/// survives one path must survive the other.
#[test]
fn folded_literal_preserves_nan_payloads_on_both_paths() {
    let elems = fold_elems();
    let both = compile_both(&folded_literal_mssa(), "jx-buf-fold-nan");
    for k in [0usize, 1, 4, 5, 6] {
        let (cl, ll) = both.f64_at(k as i64);
        assert_eq!(cl, elems[k].to_bits(), "element {k} lost its payload: {cl:#x}");
        assert_eq!(cl, ll, "element {k}: the fold and the stores disagree");
    }
}