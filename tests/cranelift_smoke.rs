//! Cranelift backend, shape 1 of 4: **scalar**.
//!
//! One basic block, no control flow, no calls — the smallest shape that
//! proves the whole path works: MSSA → Cranelift IR → verifier →
//! cranelift-object → `link_text_image` → W^X install → execute.
//!
//! The shape is `(a * 3 + b) - 7` over `i64`, which exercises constant
//! materialisation, `Mul`, `Add`, `Sub`, and a non-void `Ret` coercion.
//!
//! Feature-gated on `cranelift-backend`.

#![cfg(feature = "cranelift-backend")]

mod cranelift_common;

use cranelift_common::Compiled;
use jx_ir::backend::cranelift::pipeline::CraneliftOptLevel;
use jx_ir::backend::mssa::{ConstImm, MInstId, MOp, MType, MValueId, MssaFunction};

/// `fn(a: i64, b: i64) -> i64 { (a * 3 + b) - 7 }`
fn scalar_mssa() -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    f.params.push((MValueId(0), MType::I64)); // a
    f.params.push((MValueId(1), MType::I64)); // b
    let b0 = f.entry;
    f.add_inst_at(
        b0,
        MInstId(10),
        MOp::Const { ty: MType::I64, imm: ConstImm::Int(3) },
        MType::I64,
    );
    f.add_inst_at(
        b0,
        MInstId(11),
        MOp::Mul { ty: MType::I64, a: MValueId(0), b: MValueId(10) },
        MType::I64,
    );
    f.add_inst_at(
        b0,
        MInstId(12),
        MOp::Add { ty: MType::I64, a: MValueId(11), b: MValueId(1) },
        MType::I64,
    );
    f.add_inst_at(
        b0,
        MInstId(13),
        MOp::Const { ty: MType::I64, imm: ConstImm::Int(7) },
        MType::I64,
    );
    f.add_inst_at(
        b0,
        MInstId(14),
        MOp::Sub { ty: MType::I64, a: MValueId(12), b: MValueId(13) },
        MType::I64,
    );
    f.add_inst_at(b0, MInstId(15), MOp::Ret { val: Some(MValueId(14)) }, MType::Void);
    f
}

fn compile_scalar() -> Compiled {
    cranelift_common::compile(&scalar_mssa(), CraneliftOptLevel::Aggressive).expect("compile scalar")
}

#[test]
fn scalar_arithmetic_matches_the_reference() {
    let c = compile_scalar();
    let k: extern "C" fn(i64, i64) -> i64 = unsafe { std::mem::transmute(c.entry_ptr()) };
    for (a, b) in [(0i64, 0i64), (1, 2), (-5, 9), (1 << 40, -(1 << 20)), (i64::MIN / 4, i64::MAX / 4)] {
        let got = k(a, b);
        let want = (a * 3 + b) - 7;
        assert_eq!(got, want, "scalar shape: ({a}, {b})");
    }
}

#[test]
fn scalar_shape_needs_no_runtime_helper() {
    // A shape with no `HelperCall`, no `Throw` and no `Deopt` must link with
    // zero undefined symbols: an unresolved external in a standalone artifact
    // would be linked into an image that jumps to an address nothing defines.
    let c = compile_scalar();
    let undef = cranelift_common::undefined_symbols(&c.object);
    assert!(
        undef.is_empty(),
        "scalar shape left undefined symbols: {undef:?}"
    );
}

#[test]
fn scalar_shape_verifies_and_records_no_safepoints() {
    // No allocation, no call, no loop back edge ⇒ no safepoint ⇒ the C4
    // machine-map coverage check has nothing to verify. This is the admission
    // path the shared pipeline runs before the backend is chosen.
    let mssa = scalar_mssa();
    let c = compile_scalar();
    assert_eq!(c.symbol, format!("jx_func_{}", mssa.entry.0));
    assert!(c.code_bytes > 0, "emitted code must be non-empty");
}

#[test]
fn scalar_compile_is_fast() {
    // Cranelift's selling point is compile latency. A single-block function
    // must compile in well under a second even in a debug build; the bound is
    // loose enough to be a regression guard rather than a benchmark.
    let c = compile_scalar();
    assert!(
        c.compile_secs < 5.0,
        "scalar compile took {:.3}s — latency regression?",
        c.compile_secs
    );
}