//! Cranelift backend, shape 3 of 4: **multifn** (direct calls inside one image).
//!
//! The entry function calls a companion twice. A `DirectCall` is resolved by
//! symbol *inside the object*, so the call must be a near PC-relative `call`
//! — not an unresolved external, and not a call through a materialised
//! function pointer.
//!
//! Two properties are pinned:
//!
//! 1. **Correctness** — the callee's result is used, so the argument coercion
//!    (entry's `i64` → callee's declared `i64` parameter) and the return
//!    coercion both work.
//! 2. **Self-containment** — the object leaves NO undefined symbols. If the
//!    direct call had been lowered as an external reference, the linked image
//!    would contain a call to an address nothing defines, and
//!    `extract_undefined_symbols` would report it.
//!
//! Feature-gated on `cranelift-backend`.

#![cfg(feature = "cranelift-backend")]

mod cranelift_common;

use jx_ir::backend::cranelift::pipeline::CraneliftOptLevel;
use jx_ir::backend::mssa::{ConstImm, MInstId, MOp, MType, MValueId, MssaFunction};

/// The companion's dispatch-table id. Any non-zero value that does not
/// collide with the entry block id works; the builder names it
/// `jx_func_<this id>`.
const HELPER_FID: u32 = 7;

/// `fn helper(x: i64) -> i64 { x * x + 1 }`
fn helper_mssa() -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    f.params.push((MValueId(0), MType::I64)); // x
    let b0 = f.entry;
    f.add_inst_at(
        b0,
        MInstId(10),
        MOp::Mul { ty: MType::I64, a: MValueId(0), b: MValueId(0) },
        MType::I64,
    );
    f.add_inst_at(
        b0,
        MInstId(11),
        MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) },
        MType::I64,
    );
    f.add_inst_at(
        b0,
        MInstId(12),
        MOp::Add { ty: MType::I64, a: MValueId(10), b: MValueId(11) },
        MType::I64,
    );
    f.add_inst_at(b0, MInstId(13), MOp::Ret { val: Some(MValueId(12)) }, MType::Void);
    f
}

/// `fn main(a: i64, b: i64) -> i64 { helper(a) + helper(b) }`
fn main_mssa() -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    f.params.push((MValueId(0), MType::I64)); // a
    f.params.push((MValueId(1), MType::I64)); // b
    let b0 = f.entry;
    f.add_inst_at(
        b0,
        MInstId(20),
        MOp::DirectCall { func: HELPER_FID, args: vec![MValueId(0)], ret: MType::I64 },
        MType::I64,
    );
    f.add_inst_at(
        b0,
        MInstId(21),
        MOp::DirectCall { func: HELPER_FID, args: vec![MValueId(1)], ret: MType::I64 },
        MType::I64,
    );
    f.add_inst_at(
        b0,
        MInstId(22),
        MOp::Add { ty: MType::I64, a: MValueId(20), b: MValueId(21) },
        MType::I64,
    );
    f.add_inst_at(b0, MInstId(23), MOp::Ret { val: Some(MValueId(22)) }, MType::Void);
    // The companion travels with the image so the direct call resolves
    // internally instead of becoming an unresolved external.
    f.companions.push((HELPER_FID, helper_mssa()));
    f
}

#[test]
fn direct_call_returns_the_callees_result() {
    let mssa = main_mssa();
    let c = cranelift_common::compile(&mssa, CraneliftOptLevel::Aggressive).expect("compile multifn");
    let k: extern "C" fn(i64, i64) -> i64 = unsafe { std::mem::transmute(c.entry_ptr()) };
    for (a, b) in [(0i64, 0i64), (1, 2), (-3, 4), (12, -7), (1 << 20, 1 << 20)] {
        let want = (a * a + 1) + (b * b + 1);
        assert_eq!(k(a, b), want, "main({a}, {b})");
    }
}

#[test]
fn direct_call_resolves_inside_the_object() {
    // The whole point of `DirectCall`: no external symbol is left behind. If
    // the lowering had emitted an import, this would fail and the linked
    // image would jump to an undefined address.
    let mssa = main_mssa();
    let c = cranelift_common::compile(&mssa, CraneliftOptLevel::Aggressive).expect("compile multifn");
    let undef = cranelift_common::undefined_symbols(&c.object);
    assert!(
        undef.is_empty(),
        "multifn image left undefined symbols (direct call leaked out?): {undef:?}"
    );
}

#[test]
fn companion_symbol_is_part_of_the_image() {
    // The companion must be emitted as its own function in the same object,
    // so `symbol_sizes` reports both bodies.
    let mssa = main_mssa();
    let c = cranelift_common::compile(&mssa, CraneliftOptLevel::Aggressive).expect("compile multifn");
    let sizes = jx_ir::backend::cranelift::emit::symbol_sizes(&c.object).expect("symbol sizes");
    let entry = format!("jx_func_{}", mssa.entry.0);
    let helper = format!("jx_func_{HELPER_FID}");
    assert!(
        sizes.contains_key(&entry),
        "entry symbol {entry} missing from the object (have {:?})",
        sizes.keys().collect::<Vec<_>>()
    );
    assert!(
        sizes.contains_key(&helper),
        "companion symbol {helper} missing from the object (have {:?})",
        sizes.keys().collect::<Vec<_>>()
    );
    assert!(sizes[&entry] > 0 && sizes[&helper] > 0, "both bodies must have code");
}

#[test]
fn companion_colliding_with_the_entry_declines() {
    // A companion whose func_id equals the entry block id would produce two
    // bodies for one symbol. That must be a clean decline, not a silent
    // merge — the builder checks it before lowering anything.
    let mut mssa = main_mssa();
    mssa.companions[0].0 = mssa.entry.0;
    let err = cranelift_common::compile(&mssa, CraneliftOptLevel::Aggressive)
        .err()
        .expect("colliding companion must decline");
    assert!(
        err.contains("collides with the entry symbol"),
        "unexpected decline reason: {err}"
    );
}