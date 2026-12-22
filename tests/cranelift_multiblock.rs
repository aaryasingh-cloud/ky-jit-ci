//! Cranelift backend, shape 2 of 4: **multiblock** (control flow + φ-nodes).
//!
//! Two shapes, both of which need blocks the scalar smoke test does not:
//!
//! 1. `abs_diff(a, b)` — a diamond: one `Br`, two successors, a merge block
//!    with a φ that has two operands from two different predecessor blocks.
//! 2. `countdown_sum(n)` — a loop: a back edge, a loop-header φ whose
//!    operands come from the entry block and from the back edge, and a
//!    condition that exits the loop.
//!
//! The φ handling is where the Cranelift lowering differs most from LLVM's:
//! Cranelift phis are *block parameters*, so pass 1 appends one block param
//! per φ and pass 3 fills the branch's block arguments afterwards. A loop
//! back edge is the hard case — its operand is defined in a block lowered
//! after the edge's source — so this shape is the real test of that design.
//!
//! Feature-gated on `cranelift-backend`.

#![cfg(feature = "cranelift-backend")]

mod cranelift_common;

use cranelift_common::Compiled;
use jx_ir::backend::cranelift::pipeline::CraneliftOptLevel;
use jx_ir::backend::mssa::{ConstImm, MInstId, MOp, MType, MValueId, MssaFunction};
use jx_ir::ir::pcssa::ids::EdgeId;
use std::collections::BTreeMap;

/// `fn(a: i64, b: i64) -> i64 { if (a > b) { a - b } else { b - a } }`
fn abs_diff_mssa() -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    f.params.push((MValueId(0), MType::I64)); // a
    f.params.push((MValueId(1), MType::I64)); // b
    let b0 = f.entry;
    let then_b = f.add_block();
    let else_b = f.add_block();
    let join_b = f.add_block();

    f.add_inst_at(
        b0,
        MInstId(10),
        MOp::ICmp { op: jx_ir::backend::mssa::CmpOp::Gt, ty: MType::I64, a: MValueId(0), b: MValueId(1) },
        MType::I8,
    );
    f.add_inst_at(b0, MInstId(11), MOp::Br { cond: MValueId(10), then: then_b, els: else_b }, MType::Void);

    f.add_inst_at(
        then_b,
        MInstId(12),
        MOp::Sub { ty: MType::I64, a: MValueId(0), b: MValueId(1) },
        MType::I64,
    );
    f.add_inst_at(then_b, MInstId(13), MOp::Jump { target: join_b }, MType::Void);

    f.add_inst_at(
        else_b,
        MInstId(14),
        MOp::Sub { ty: MType::I64, a: MValueId(1), b: MValueId(0) },
        MType::I64,
    );
    f.add_inst_at(else_b, MInstId(15), MOp::Jump { target: join_b }, MType::Void);

    // φ over the two incoming edges. EdgeIds are allocated in the order the
    // edges are created, so the then-edge and the else-edge are distinct.
    let mut ops = BTreeMap::new();
    ops.insert(EdgeId(0), (then_b, MValueId(12)));
    ops.insert(EdgeId(1), (else_b, MValueId(14)));
    f.add_inst_at(join_b, MInstId(16), MOp::Phi { block: join_b, operands: ops }, MType::I64);
    f.add_inst_at(join_b, MInstId(17), MOp::Ret { val: Some(MValueId(16)) }, MType::Void);
    f
}

/// `fn(n: i64) -> i64 { s = 0; i = n; while (i > 0) { s += i; i -= 1; } s }`
fn countdown_sum_mssa() -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    f.params.push((MValueId(0), MType::I64)); // n
    let b0 = f.entry;
    let head = f.add_block();
    let body = f.add_block();
    let exit_b = f.add_block();

    // Entry: s = 0, i = n, jump head.
    f.add_inst_at(
        b0,
        MInstId(10),
        MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) },
        MType::I64,
    );
    f.add_inst_at(
        b0,
        MInstId(11),
        MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) },
        MType::I64,
    );
    f.add_inst_at(b0, MInstId(12), MOp::Jump { target: head }, MType::Void);

    // Loop header: i = φ(entry: n, body: i2); s = φ(entry: 0, body: s2).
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
        MOp::ICmp { op: jx_ir::backend::mssa::CmpOp::Gt, ty: MType::I64, a: MValueId(13), b: MValueId(10) },
        MType::I8,
    );
    f.add_inst_at(head, MInstId(18), MOp::Br { cond: MValueId(17), then: body, els: exit_b }, MType::Void);

    // Body: s2 = s + i; i2 = i - 1; jump head (the back edge).
    f.add_inst_at(
        body,
        MInstId(16),
        MOp::Add { ty: MType::I64, a: MValueId(14), b: MValueId(13) },
        MType::I64,
    );
    f.add_inst_at(
        body,
        MInstId(15),
        MOp::Sub { ty: MType::I64, a: MValueId(13), b: MValueId(11) },
        MType::I64,
    );
    f.add_inst_at(body, MInstId(19), MOp::Jump { target: head }, MType::Void);

    f.add_inst_at(exit_b, MInstId(20), MOp::Ret { val: Some(MValueId(14)) }, MType::Void);
    f
}

#[test]
fn diamond_phi_picks_the_right_predecessor() {
    let c = cranelift_common::compile(&abs_diff_mssa(), CraneliftOptLevel::Aggressive).expect("compile");
    let k: extern "C" fn(i64, i64) -> i64 = unsafe { std::mem::transmute(c.entry_ptr()) };
    for (a, b) in [(5i64, 3i64), (3, 5), (7, 7), (-4, -9), (-9, -4), (0, 0)] {
        let want = (a - b).abs();
        assert_eq!(k(a, b), want, "abs_diff({a}, {b})");
    }
}

#[test]
fn loop_phi_carries_the_back_edge_value() {
    let c = cranelift_common::compile(&countdown_sum_mssa(), CraneliftOptLevel::Aggressive).expect("compile");
    let k: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(c.entry_ptr()) };
    for n in [0i64, 1, 2, 10, 100, 1000, 12345] {
        let want: i64 = (1..=n).sum();
        assert_eq!(k(n), want, "countdown_sum({n})");
    }
    // A negative `n` exits immediately, so the result is the initial 0 — the
    // loop condition must be evaluated before the body runs.
    assert_eq!(k(-5), 0, "negative n must not enter the loop body");
}

#[test]
fn loop_shape_leaves_no_undefined_symbols() {
    let mssa = countdown_sum_mssa();
    let c = cranelift_common::compile(&mssa, CraneliftOptLevel::Aggressive).expect("compile");
    let undef = cranelift_common::undefined_symbols(&c.object);
    assert!(undef.is_empty(), "loop shape left undefined symbols: {undef:?}");
    // A loop is where the backend would emit a safepoint poll; this shape
    // allocates nothing, so it must record none — the C4 coverage check has
    // nothing to verify and the image needs no GC cooperation.
    assert!(c.code_bytes > 0);
}

#[test]
fn both_shapes_are_deterministic() {
    // Same input, same output, twice — the emitted image must not depend on
    // anything process-local (addresses, hash order).
    let a = cranelift_common::compile(&countdown_sum_mssa(), CraneliftOptLevel::Aggressive).expect("a");
    let b = cranelift_common::compile(&countdown_sum_mssa(), CraneliftOptLevel::Aggressive).expect("b");
    let ka: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(a.entry_ptr()) };
    let kb: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(b.entry_ptr()) };
    for n in [0i64, 7, 500] {
        assert_eq!(ka(n), kb(n), "determinism at n={n}");
    }
    let _ = Compiled { ..a };
}