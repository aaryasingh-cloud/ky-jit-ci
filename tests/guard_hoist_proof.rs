//! Guard-hoisting proof contract (workstream C, soundness fix).
//!
//! `ir::guards::GuardHoister` used to mark a guard `discharged` on a
//! `loop_depth` heuristic alone: it attributed the guard's operand to a block
//! by *VReg number* — the first block carrying a parameter with that number,
//! which for a loop body's parameter is the **entry block's** parameter — and
//! compared that block's loop depth with the guard's. `discharged` is what
//! `tiers::t1_speculative::build_trap_table` keys on to **drop the guard's
//! trap entry**, so an unproven "hoist" silently removed a trap entry and
//! inflated the discharged-gap measurement.
//!
//! These tests pin the conservative rule: a guard is marked discharged only
//! with a real proof — dominance (a dominating definition from outside every
//! loop) + effect (nothing between the definition and the guard can invalidate
//! the property) + invalidation (every dependency the guard names is covered
//! by a registered trigger and its shape epoch is current). Otherwise the
//! guard keeps its check, keeps its trap entry, and is not counted.

use jx_ir::ir::guards::{
    compute_dominators, Guard, GuardEpoch, GuardHoister, GuardKind, HoistRefusal,
    InvalidationRegistry, InvalidationTrigger,
};
use jx_ir::ir::types::Type;
use jx_ir::region::{ArenaVec, Region};
use jx_ir::ssa::braun::{
    BraunBuilder, BId, FId, Function, Module, Op, ShapeId, TrapId, VReg,
};
use jx_ir::tiers::t1_speculative::{clone_function, T1Compiler, T1Output};

/// `for (i = 0; i < 10; i = i + 1) { ... }` with the induction variable typed
/// `JxValue` inside the body, so the body's `i + 1` opens a type gap on a
/// **loop-carried** value.
///
/// Block 0 (entry): param `n`; `c = 0`; `jump header(c)`
/// Block 1 (header): param `i`; `t = 10`; `cond = i < t`; `branch body / exit`
/// Block 2 (body): param `i` (JxValue); `one = 1`; `sum = i + one`; `jump header(sum)`
/// Block 3 (exit): `z = 0`; `return z`
///
/// The body has no IR-level trap site (no `Guard*`, no checked arithmetic, no
/// divide, no allocation, no call), so its trap table holds exactly the gap
/// guards pass 5 enumerated.
fn loop_with_carried_induction_var(region: &mut Region) -> Function {
    let mut b = BraunBuilder::new(region);
    b.start_function(
        FId(1),
        "count".into(),
        vec![("n".into(), Type::I32 { range: None })],
    );
    let zero = b.emit(Op::ConstInt { value: 0, ty: Type::I32 { range: Some((0, 0)) } });

    let header = b.new_block(vec![(VReg(0), Type::I32 { range: None })]);
    // The body's view of the induction variable is unproven: a `JxValue`.
    let body = b.new_block(vec![(VReg(0), Type::JxValue)]);
    let exit = b.new_block(vec![]);

    b.jump_with_args(header, vec![zero]);

    b.set_current_block(header);
    let ten = b.emit(Op::ConstInt { value: 10, ty: Type::I32 { range: Some((10, 10)) } });
    let cond = b.emit(Op::I32Lt { left: VReg(0), right: ten });
    b.branch_with_args(cond, body, vec![], exit, vec![]);

    b.set_current_block(body);
    let one = b.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1, 1)) } });
    let sum = b.emit(Op::I32Add { left: VReg(0), right: one, ty: Type::I32 { range: None } });
    b.jump_with_args(header, vec![sum]);

    b.set_current_block(exit);
    let z = b.emit(Op::ConstInt { value: 0, ty: Type::I32 { range: Some((0, 0)) } });
    b.return_(z);

    b.finish_function()
}

/// The body block of the loop above (block 2).
const BODY: BId = BId(2);

/// A type gap on the body's induction variable: the value the guard checks is
/// the body's block parameter, i.e. a **loop-carried merge**.
fn carried_guard() -> Guard {
    Guard {
        id: TrapId(0),
        kind: GuardKind::Type { value: VReg(0), expected: Type::I32 { range: None } },
        block: BODY,
        // The body's ops are `one = 1` (0), `sum = i + one` (1), `jump` (2).
        op_index: 1,
        discharged: false,
    }
}

/// Compile `f` through the real T1 pipeline.
fn compile(f: &Function) -> T1Output {
    let mut region = Region::new();
    let mut module = Module {
        globals: Vec::new(),
        shapes: Vec::new(),
        functions: ArenaVec::new(&mut region),
        transitions: Default::default(),
        trap_table: Default::default(),
        gc_map: Default::default(),
        pic_tables: Vec::new(),
        pgo: None,
        perf_map: Default::default(),
    };
    module.functions.push(clone_function(f, &mut region));
    let mut c = T1Compiler::new(&mut region, &mut module, None);
    c.compile_function(f, None).expect("T1 compiles the loop")
}

// ---------------------------------------------------------------------------
// (1) Reproduction: the mis-attributed def block discharged a carried guard
// ---------------------------------------------------------------------------

#[test]
fn repro_a_loop_carried_guard_is_not_discharged() {
    let mut region = Region::new();
    let f = loop_with_carried_induction_var(&mut region);
    assert_eq!(f.blocks[BODY.0 as usize].loop_depth, 1, "the body is in a loop");

    let mut guards = vec![carried_guard()];
    GuardHoister::hoist(&f, &mut guards);

    // The guard's operand is the body's own parameter — a merge of the
    // pre-loop value and every back-edge value. It is redefined on every
    // iteration, so it is *not* loop-invariant and the guard must stay.
    //
    // The old heuristic attributed `VReg(0)` to the entry block's parameter
    // `n` (the first block carrying a parameter numbered 0), found
    // `loop_depth 0 <= 1`, and discharged the guard.
    assert!(
        !guards[0].discharged,
        "a loop-carried merge is not loop-invariant: the guard keeps its check"
    );
    assert_eq!(
        GuardHoister::refusal(&f, &carried_guard(), &InvalidationRegistry::new(), &[]),
        Some(HoistRefusal::NoDominatingDef)
    );
}

#[test]
fn repro_the_trap_entry_of_an_unproven_guard_survives() {
    let mut region = Region::new();
    let f = loop_with_carried_induction_var(&mut region);
    let out = compile(&f);

    // The body's `i + 1` opens gaps on loop-carried values: the induction
    // variable is not proved `I32`, and the sum's range is not proved to fit.
    assert!(out.gaps.inserted >= 1, "the carried type gap, and the overflow gap");

    // The invariant that matters: `build_trap_table` drops the entry of every
    // `discharged` guard, so an unproven discharge leaves the table incomplete
    // against its own documented invariant ("every trap the body can take has
    // a resume recipe"). Every enumerated gap keeps an entry here, and every
    // entry names the guarded add in the body.
    //
    // (The split between `inserted` and `discharged` is not asserted exactly:
    // `GuardDischarge` records types under `local_vreg_of`, which erases the
    // block index, so *which* of two same-numbered values in different blocks
    // wins is `HashMap`-order dependent — a pre-existing order-dependence in
    // pass 17, reported separately. The hoister's own contribution is pinned
    // exactly by `repro_a_loop_carried_guard_is_not_discharged`.)
    assert_eq!(
        out.trap_table.traps.len() as u32,
        out.gaps.inserted - out.gaps.discharged,
        "every enumerated gap keeps its trap entry"
    );
    for t in &out.trap_table.traps {
        assert_eq!(t.block, BODY);
        assert_eq!(t.op_index, 1, "the resume point precedes the guarded add");
    }
}

#[test]
fn repro_the_discharged_measurement_counts_only_proofs() {
    // The over-report this fixes: `gaps.discharged` is quoted as measurement
    // integrity ("how many pins the proofs closed"), and the hoister used to
    // add unproven "hoists" to it. With the proof in place the number counts
    // only guards whose checks were proven redundant, so the residual pin
    // count the allocator and the pinned-set report are accountable for is
    // the honest one.
    let mut region = Region::new();
    let f = loop_with_carried_induction_var(&mut region);
    let out = compile(&f);

    // Nothing in this loop is proven redundant by the hoister: both gaps sit on
    // loop-carried values, so the discharged count carries no hoister
    // contribution at all.
    let mut guards = vec![carried_guard()];
    let report = GuardHoister::hoist(&f, &mut guards);
    assert_eq!(report.discharged, 0, "the hoister proved nothing here");
    assert_eq!(report.retained, 1);

    // And the table stays complete whatever pass 17 closed on its own.
    assert_eq!(out.gaps.inserted, out.gaps.residual() + out.gaps.discharged);
    assert_eq!(out.trap_table.traps.len() as u32, out.gaps.inserted - out.gaps.discharged);
}

// ---------------------------------------------------------------------------
// (2) The three legs of the proof
// ---------------------------------------------------------------------------

/// A loop whose body is pure arithmetic, with the induction variable carried
/// in the header's parameters:
///
/// Block 0 (entry): param `n`; four constants; `jump header(c1, n)`
/// Block 1 (header): params `i`, `n`; `cond = i < n`; `branch body / exit`
/// Block 2 (body): `sum = i + i`; `jump header(sum, n)`
/// Block 3 (exit): `return i`
///
/// The body takes no parameters, so `VReg(4)` — the entry's fourth constant —
/// is defined by neither the body nor the header: read in the body it resolves
/// to the entry block's definition, which dominates the body and the body's
/// only predecessor and sits in no loop.
fn pure_loop(region: &mut Region) -> Function {
    let mut b = BraunBuilder::new(region);
    b.start_function(FId(1), "pure".into(), vec![("n".into(), Type::I32 { range: None })]);
    let c1 = b.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1, 1)) } });
    let _c2 = b.emit(Op::ConstInt { value: 2, ty: Type::I32 { range: Some((2, 2)) } });
    let _c3 = b.emit(Op::ConstInt { value: 3, ty: Type::I32 { range: Some((3, 3)) } });
    let _c4 = b.emit(Op::ConstInt { value: 4, ty: Type::I32 { range: Some((4, 4)) } });
    let header = b.new_block(vec![
        (VReg(0), Type::I32 { range: None }),
        (VReg(1), Type::I32 { range: None }),
    ]);
    let body = b.new_block(vec![]);
    let exit = b.new_block(vec![]);
    b.jump_with_args(header, vec![c1, VReg(0)]);
    b.set_current_block(header);
    let cond = b.emit(Op::I32Lt { left: VReg(0), right: VReg(1) });
    b.branch_with_args(cond, body, vec![], exit, vec![]);
    b.set_current_block(body);
    let sum = b.emit(Op::I32Add { left: VReg(0), right: VReg(0), ty: Type::I32 { range: None } });
    b.jump_with_args(header, vec![sum, VReg(1)]);
    b.set_current_block(exit);
    b.return_(VReg(0));
    b.finish_function()
}

/// The operand `pure_loop`'s guards are about: `VReg(4)`, defined by the entry
/// block's fourth constant.
const PURE_OPERAND: VReg = VReg(4);

#[test]
fn a_dominating_pure_guard_is_discharged() {
    let mut region = Region::new();
    let f = pure_loop(&mut region);
    assert_eq!(f.blocks[BODY.0 as usize].loop_depth, 1);

    let mut guards = vec![Guard {
        id: TrapId(0),
        kind: GuardKind::Type { value: PURE_OPERAND, expected: Type::I32 { range: None } },
        block: BODY,
        op_index: 0,
        discharged: false,
    }];
    let report = GuardHoister::hoist(&f, &mut guards);
    assert!(
        guards[0].discharged,
        "a dominating, pure, uncovered-by-nothing guard is proven redundant"
    );
    assert_eq!(report.discharged, 1);
    assert_eq!(report.retained, 0);
}

#[test]
fn a_sibling_block_def_is_not_dominating_so_the_guard_stays() {
    // The guard's operand is defined in a block that does not dominate the
    // guard's block — the two are alternatives of one branch — and no
    // dominating block defines it either, so there is no dominance proof.
    //
    // Block 0 (entry): param `p`; `c = 0`; `cond = p == c`; `branch then / else`
    // Block 1 (then): five constants; `jump header(t0)`
    // Block 2 (else): one constant; `jump header(e0)`
    // Block 3 (header): param `i`; `cond = i < 10`; `branch body / exit`
    // Block 4 (body): param `i`; `sum = i + i`; `jump header(sum)`
    // Block 5 (exit): `return i`
    let mut region = Region::new();
    let mut b = BraunBuilder::new(&mut region);
    b.start_function(FId(1), "siblings".into(), vec![("p".into(), Type::I32 { range: None })]);
    let c = b.emit(Op::ConstInt { value: 0, ty: Type::I32 { range: Some((0, 0)) } });
    let cond = b.emit(Op::I32Eq { left: VReg(0), right: c });
    let then_b = b.new_block(vec![]);
    let else_b = b.new_block(vec![]);
    let header = b.new_block(vec![(VReg(0), Type::I32 { range: None })]);
    let body = b.new_block(vec![(VReg(0), Type::I32 { range: None })]);
    let exit = b.new_block(vec![]);
    b.branch_with_args(cond, then_b, vec![], else_b, vec![]);

    // `then` defines VReg(0..4); `else` defines only VReg(0). Neither
    // dominates the body, which is reachable through either arm.
    b.set_current_block(then_b);
    let t0 = b.emit(Op::ConstInt { value: 10, ty: Type::I32 { range: Some((10, 10)) } });
    let _t1 = b.emit(Op::ConstInt { value: 11, ty: Type::I32 { range: Some((11, 11)) } });
    let _t2 = b.emit(Op::ConstInt { value: 12, ty: Type::I32 { range: Some((12, 12)) } });
    let _t3 = b.emit(Op::ConstInt { value: 13, ty: Type::I32 { range: Some((13, 13)) } });
    let _t4 = b.emit(Op::ConstInt { value: 14, ty: Type::I32 { range: Some((14, 14)) } });
    b.jump_with_args(header, vec![t0]);

    b.set_current_block(else_b);
    let e0 = b.emit(Op::ConstInt { value: 20, ty: Type::I32 { range: Some((20, 20)) } });
    b.jump_with_args(header, vec![e0]);

    b.set_current_block(header);
    let ten = b.emit(Op::ConstInt { value: 10, ty: Type::I32 { range: Some((10, 10)) } });
    let hcond = b.emit(Op::I32Lt { left: VReg(0), right: ten });
    b.branch_with_args(hcond, body, vec![], exit, vec![]);

    b.set_current_block(body);
    let sum = b.emit(Op::I32Add { left: VReg(0), right: VReg(0), ty: Type::I32 { range: None } });
    b.jump_with_args(header, vec![sum]);

    b.set_current_block(exit);
    b.return_(VReg(0));
    let f = b.finish_function();

    assert_eq!(f.blocks[body.0 as usize].loop_depth, 1);
    let guard = Guard {
        id: TrapId(0),
        // VReg(3) is defined only in `then`, which does not dominate the body.
        kind: GuardKind::Type { value: VReg(3), expected: Type::I32 { range: None } },
        block: body,
        op_index: 0,
        discharged: false,
    };
    let mut guards = vec![guard];
    GuardHoister::hoist(&f, &mut guards);
    assert!(
        !guards[0].discharged,
        "a definition that does not dominate the guard proves nothing"
    );
    assert_eq!(
        GuardHoister::refusal(&f, &guards[0], &InvalidationRegistry::new(), &[]),
        Some(HoistRefusal::NoDominatingDef)
    );
}

#[test]
fn an_intervening_effect_blocks_the_proof() {
    // Same loop as the pure case, but the body stores through the value the
    // guard is about: the store can change the property between the
    // (would-be) hoisted check and the guard's site.
    let mut region = Region::new();
    let mut b = BraunBuilder::new(&mut region);
    b.start_function(FId(1), "impure".into(), vec![("n".into(), Type::I32 { range: None })]);
    let c1 = b.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1, 1)) } });
    let _c2 = b.emit(Op::ConstInt { value: 2, ty: Type::I32 { range: Some((2, 2)) } });
    let _c3 = b.emit(Op::ConstInt { value: 3, ty: Type::I32 { range: Some((3, 3)) } });
    let _c4 = b.emit(Op::ConstInt { value: 4, ty: Type::I32 { range: Some((4, 4)) } });
    let header = b.new_block(vec![
        (VReg(0), Type::I32 { range: None }),
        (VReg(1), Type::I32 { range: None }),
    ]);
    let body = b.new_block(vec![]);
    let exit = b.new_block(vec![]);
    b.jump_with_args(header, vec![c1, VReg(0)]);
    b.set_current_block(header);
    let cond = b.emit(Op::I32Lt { left: VReg(0), right: VReg(1) });
    b.branch_with_args(cond, body, vec![], exit, vec![]);
    b.set_current_block(body);
    let _st = b.emit(Op::Store {
        object: VReg(0),
        offset: 0,
        value: VReg(0),
        ty: Type::I32 { range: None },
    });
    let sum = b.emit(Op::I32Add { left: VReg(0), right: VReg(0), ty: Type::I32 { range: None } });
    b.jump_with_args(header, vec![sum, VReg(1)]);
    b.set_current_block(exit);
    b.return_(VReg(0));
    let f = b.finish_function();

    let guard = Guard {
        id: TrapId(0),
        kind: GuardKind::Type { value: PURE_OPERAND, expected: Type::I32 { range: None } },
        block: BODY,
        op_index: 1,
        discharged: false,
    };
    let mut guards = vec![guard];
    GuardHoister::hoist(&f, &mut guards);
    assert!(
        !guards[0].discharged,
        "an intervening store does not commute with the guard's read"
    );
    assert_eq!(
        GuardHoister::refusal(&f, &guards[0], &InvalidationRegistry::new(), &[]),
        Some(HoistRefusal::InterveningEffect { block: BODY })
    );
}

#[test]
fn an_uncovered_or_stale_invalidation_blocks_the_proof() {
    // A guard that names a shape dependency is discharged only when a
    // registered trigger covers that dependency *and* the shape's epoch is
    // still the one the guard was validated against.
    let mut region = Region::new();
    let f = pure_loop(&mut region);
    let shape = ShapeId(7);

    let guard = Guard {
        id: TrapId(0),
        kind: GuardKind::Shape { value: PURE_OPERAND, shape },
        block: BODY,
        op_index: 0,
        discharged: false,
    };

    // No registry: the shape dependency is uncovered, so the proof fails closed.
    let empty = InvalidationRegistry::new();
    assert!(!GuardHoister::proof(&f, &guard).holds());

    // A registry that covers the shape, with the epoch the guard was validated
    // against still current: the invalidation leg holds.
    let mut covering = InvalidationRegistry::new();
    covering.register(InvalidationTrigger::ShapeTransition { shape });
    covering.register(InvalidationTrigger::ProtoMutation { shape });
    let live = GuardEpoch::current(shape);
    assert!(GuardHoister::proof_with(&f, &compute_dominators(&f), &guard, &covering, &[live]).holds());

    // The same registry, but the shape's epoch moved since the guard was
    // taken: the re-check point of the C2 retry rule fails, so the guard stays.
    let stale = GuardEpoch::new(shape, live.epoch.wrapping_add(1));
    assert!(!GuardHoister::proof_with(&f, &compute_dominators(&f), &guard, &covering, &[stale]).holds());
    assert_eq!(
        GuardHoister::refusal(&f, &guard, &covering, &[stale]),
        Some(HoistRefusal::StaleEpoch { shape })
    );

    // A registry that covers a *different* shape covers nothing here.
    let mut other = InvalidationRegistry::new();
    other.register(InvalidationTrigger::ShapeTransition { shape: ShapeId(8) });
    assert!(!GuardHoister::proof_with(&f, &compute_dominators(&f), &guard, &other, &[live]).holds());

    // And the hoister follows the proof in both directions.
    let mut guards = vec![guard.clone()];
    GuardHoister::hoist_with_registry(&f, &mut guards, &covering, &[live]);
    assert!(guards[0].discharged);

    let mut guards = vec![guard];
    GuardHoister::hoist_with_registry(&f, &mut guards, &covering, &[stale]);
    assert!(!guards[0].discharged);
}

#[test]
fn the_report_counts_only_proven_discharges() {
    let mut region = Region::new();
    let f = loop_with_carried_induction_var(&mut region);

    let mut guards = vec![carried_guard()];
    let report = GuardHoister::hoist(&f, &mut guards);
    assert_eq!(report.discharged, 0, "nothing was proven");
    assert_eq!(report.retained, 1, "the carried guard was retained");
    assert!(!guards[0].discharged);
}