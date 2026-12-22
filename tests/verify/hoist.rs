//! Contract C — PC-SSA guard hoisting, end to end (producer → verifier).
//!
//! The sections are ordered the way the contract demands: **every refusal
//! leg is proven before any admission**. A hoist is licensed only when the
//! independent verifier (`verify::hoist`) re-derives dominance, the crossed
//! path's effect cleanliness, the whole body's invalidation freedom, the
//! alias witnesses, the C2 registry coverage and the C1 epoch — and every
//! clause here is exercised by a test that *breaks exactly that clause*.
//!
//! What the suite pins, beyond the refusals:
//!
//! * **A hoist is a MOVE, never a discharge.** An admitted guard still runs
//!   exactly once, at the pre-header (`apply_hoist`), and the body's recipe
//!   loses it — so the trap entry, the deopt resume recipe and the C2 retry
//!   rule all survive. `guard_execution_count` proves the count goes from
//!   `trip_count` to `1`, never to `0`.
//! * **No speculative removal of effects.** The body's stores, loads and
//!   their order are untouched; only how many times an invariant predicate
//!   is tested changes.
//! * **A footprint never bypasses an effect clause.** A known footprint
//!   attached to an observable/throwing instruction proves nothing
//!   (`EffectSummary::footprint_admits_invalidation` is re-checked here).
//! * **Observable iterations are preserved.** The crossed-path leg refuses
//!   a hoist that would let an early trap preempt an effect the original
//!   order performs.

use std::collections::{BTreeMap, HashMap};

use jx_ir::ir::facts::grammar::Fact;
use jx_ir::ir::guards::{InvalidationRegistry, InvalidationTrigger};
use jx_ir::ir::pcssa::block::{Phi, Terminator};
use jx_ir::ir::pcssa::effects::{EffectSummary, Footprint, FootprintRegion, LeaseInterval};
use jx_ir::ir::pcssa::hoist::{
    apply_hoist, effect_table, generic_effect_of, guard_execution_count, GuardHoistProposal,
    GuardHoister, GuardInventory,
};
use jx_ir::ir::pcssa::ids::{BlockId, EdgeId, InstId, PhiId, ValueId};
use jx_ir::ir::pcssa::memory::FactSet;
use jx_ir::ir::pcssa::ops::{Guard, PcConst, PcOp, PropertyKey};
use jx_ir::ir::pcssa::value::ValueDefinition;
use jx_ir::ir::types::ElemKind;
use jx_ir::ssa::braun::ShapeId;
use jx_ir::verify::hoist::{
    refusal_category, verify_guard_hoist, verify_guard_hoists, HoistRefusal, HoistStats,
    HoistVerifyCtx,
};
use jx_ir::verify::PcssaFunction;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

const RECEIVER: ValueId = ValueId(1);
const I: ValueId = ValueId(6); // the header φ (induction variable)
const N: ValueId = ValueId(3);
const ARR: ValueId = ValueId(4);
const GUARD_SITE: InstId = InstId(6);
const HEADER: BlockId = BlockId(1);
const BODY: BlockId = BlockId(2);
const EXIT: BlockId = BlockId(3);
const PRE_HEADER: BlockId = BlockId(0);
const SHAPE: ShapeId = ShapeId(3);
const EPOCH: u32 = 1;

/// `for (i = 0; i < 8; i++) { g(o); a[i] = a[i] + a[i]; }`
///
/// The guard site is the first instruction of the body: a direct-offset
/// load (`TerminalAction::LoadOffset` lowered), guarded by a recipe on the
/// loop-invariant receiver `o`. Everything else in the loop is a typed-array
/// access plus pure arithmetic.
fn typed_array_loop() -> PcssaFunction {
    let mut f = PcssaFunction::new(BlockId(0));
    // b0 — entry / pre-header.
    f.blocks.insert(
        BlockId(0),
        vec![InstId(0), InstId(1), InstId(2), InstId(3), InstId(4)],
    );
    f.insts.insert(InstId(0), PcOp::Param { idx: 0 }); // v1: receiver o
    f.insts.insert(InstId(1), PcOp::Const { val: PcConst::Int(0) }); // v2: i
    f.insts.insert(InstId(2), PcOp::Const { val: PcConst::Int(8) }); // v3: n
    f.insts.insert(InstId(3), PcOp::AllocArray { len: N }); // v4: a
    f.insts.insert(InstId(4), PcOp::TypedArrayKind { arr: ARR, kind: "F64" }); // v5
    for (v, i) in [(1u32, 0u32), (2, 1), (3, 2), (4, 3), (5, 4)] {
        f.value_defs
            .insert(ValueId(v), ValueDefinition::Instruction(InstId(i)));
    }
    f.terminators.insert(BlockId(0), Terminator::Jump { target: HEADER });
    // b1 — header: φ(i), the condition.
    f.blocks.insert(HEADER, vec![InstId(5)]);
    f.insts.insert(InstId(5), PcOp::Lt { a: I, b: N }); // v7
    f.value_defs
        .insert(ValueId(7), ValueDefinition::Instruction(InstId(5)));
    f.terminators.insert(
        HEADER,
        Terminator::CondBranch { cond: ValueId(7), then: BODY, r#else: EXIT },
    );
    let mut phi = Phi::new(PhiId(0), I, HEADER);
    phi.operands.insert(EdgeId(0), ValueId(2)); // entry → 0
    phi.operands.insert(EdgeId(1), ValueId(11)); // latch → i + 1
    f.phis.insert(HEADER, vec![phi]);
    // b2 — body: guard site, load, add, store, increment.
    f.blocks.insert(
        BODY,
        vec![GUARD_SITE, InstId(7), InstId(8), InstId(9), InstId(10)],
    );
    f.insts.insert(GUARD_SITE, PcOp::Load { addr: RECEIVER, offset: 0 }); // v8
    f.insts.insert(InstId(7), PcOp::TypedArrayLoad { arr: ARR, idx: I }); // v9
    f.insts.insert(InstId(8), PcOp::Add { a: ValueId(9), b: ValueId(9) }); // v10
    f.insts.insert(
        InstId(9),
        PcOp::TypedArrayStore { arr: ARR, idx: I, val: ValueId(10) },
    );
    f.insts.insert(InstId(10), PcOp::Add { a: I, b: ValueId(2) }); // v11 = i + 1
    for (v, i) in [
        (8u32, GUARD_SITE.0),
        (9, 7),
        (10, 8),
        (11, 10),
    ] {
        f.value_defs
            .insert(ValueId(v), ValueDefinition::Instruction(InstId(i)));
    }
    f.terminators.insert(BODY, Terminator::Jump { target: HEADER });
    // b3 — exit.
    f.blocks.insert(EXIT, vec![InstId(11)]);
    f.insts.insert(InstId(11), PcOp::Return { val: None });
    f.terminators.insert(EXIT, Terminator::Return { value: None });
    f
}

/// The effect table of [`typed_array_loop`] with the two typed-array
/// accesses refined the way `verify::spp::refined_effect` refines a proven
/// access: no throw, no user code. The store also carries the verified
/// DORADD footprint that proves it writes only `a`'s data bytes.
fn refined_effects(f: &PcssaFunction) -> HashMap<InstId, EffectSummary> {
    let mut effects = effect_table(f);
    for inst in [InstId(7), InstId(9)] {
        let mut e = generic_effect_of(f.op(inst).unwrap());
        e.may_throw = false;
        e.may_call_user_code = false;
        effects.insert(inst, e);
    }
    let mut store = effects.get(&InstId(9)).unwrap().clone();
    store = store.with_footprint(Footprint::known(
        std::iter::empty().collect(),
        [FootprintRegion::Lease(LeaseInterval {
            base: ARR,
            start: 0,
            end: 64,
        })]
        .into_iter()
        .collect(),
        EPOCH as u64,
    ));
    effects.insert(InstId(9), store);
    effects
}

/// The verified DORADD footprint table matching [`refined_effects`].
fn verified_footprints() -> jx_ir::ir::pcssa::effects::FootprintTable {
    let mut t = jx_ir::ir::pcssa::effects::FootprintTable::new();
    for inst in [InstId(7), InstId(9)] {
        let (reads, writes) = if inst == InstId(7) {
            (
                [FootprintRegion::Lease(LeaseInterval {
                    base: ARR,
                    start: 0,
                    end: 64,
                })]
                .into_iter()
                .collect::<std::collections::BTreeSet<_>>(),
                std::collections::BTreeSet::new(),
            )
        } else {
            (
                std::collections::BTreeSet::new(),
                [FootprintRegion::Lease(LeaseInterval {
                    base: ARR,
                    start: 0,
                    end: 64,
                })]
                .into_iter()
                .collect::<std::collections::BTreeSet<_>>(),
            )
        };
        t.insert(inst, Footprint::known(reads, writes, EPOCH as u64));
    }
    t
}

/// The facts the fixture's guards rely on, witness-admitted.
fn shape_facts() -> FactSet {
    let mut s = FactSet::new();
    s.admit(&Fact::NonNull(RECEIVER));
    s.admit(&Fact::ShapeFact(RECEIVER, SHAPE));
    s
}

/// A registry that covers every shape-keyed trigger for `SHAPE`.
fn covering_registry() -> InvalidationRegistry {
    let mut r = InvalidationRegistry::new();
    r.register(InvalidationTrigger::ShapeTransition { shape: SHAPE });
    r.register(InvalidationTrigger::ProtoMutation { shape: SHAPE });
    r.register(InvalidationTrigger::PropertyDelete { shape: SHAPE });
    r.register(InvalidationTrigger::DescriptorChange { shape: SHAPE });
    r
}

fn current_epochs() -> HashMap<ShapeId, u32> {
    let mut m = HashMap::new();
    m.insert(SHAPE, EPOCH);
    m
}

/// The verifier context every test drives.
fn ctx<'a>(
    f: &'a PcssaFunction,
    effects: &'a HashMap<InstId, EffectSummary>,
    facts: &'a FactSet,
    footprints: Option<&'a jx_ir::ir::pcssa::effects::FootprintTable>,
    registry: &'a InvalidationRegistry,
    epochs: &'a HashMap<ShapeId, u32>,
    inventory: &'a GuardInventory,
) -> HoistVerifyCtx<'a> {
    HoistVerifyCtx {
        func: f,
        inventory,
        effects,
        facts,
        footprints,
        registry,
        current_epochs: epochs,
    }
}

/// A proposal for the shape guard at the guard site of [`typed_array_loop`].
fn shape_proposal() -> GuardHoistProposal {
    GuardHoistProposal {
        inst: GUARD_SITE,
        guard: Guard::GuardShape { receiver: RECEIVER, expected_shape: SHAPE },
        header: HEADER,
        pre_header: PRE_HEADER,
        validated_epoch: EPOCH,
    }
}

fn shape_inventory() -> GuardInventory {
    let mut inv = GuardInventory::new();
    inv.insert(
        GUARD_SITE,
        vec![Guard::GuardShape { receiver: RECEIVER, expected_shape: SHAPE }],
    );
    inv
}

/// Drive the full producer → verifier path over one fixture.
fn run(
    f: &PcssaFunction,
    effects: &HashMap<InstId, EffectSummary>,
    facts: &FactSet,
    footprints: Option<&jx_ir::ir::pcssa::effects::FootprintTable>,
    registry: &InvalidationRegistry,
    epochs: &HashMap<ShapeId, u32>,
    inventory: &GuardInventory,
) -> Vec<Result<jx_ir::verify::hoist::HoistAdmission, HoistRefusal>> {
    let c = ctx(f, effects, facts, footprints, registry, epochs, inventory);
    let hoister = GuardHoister::new(EPOCH);
    let proposals = hoister.propose(f, inventory);
    verify_guard_hoists(&c, &proposals).0
}

// ---------------------------------------------------------------------------
// A — NEGATIVE: dominance
// ---------------------------------------------------------------------------

/// A guard whose operand is the loop's induction variable reads a value
/// defined in the header, which does not dominate the pre-header. This is
/// the shape the retired Braun `GuardHoister` got wrong (it compared
/// `loop_depth`, which says nothing about dominance).
///
/// The producer's cheap pre-filter already drops it, so the proposal is
/// driven through the verifier directly to prove the dominance leg itself
/// refuses it rather than relying on the filter.
#[test]
fn a_guard_reading_the_induction_variable_is_refused_for_dominance() {
    let f = typed_array_loop();
    let effects = refined_effects(&f);
    let facts = shape_facts();
    let registry = covering_registry();
    let epochs = current_epochs();
    let footprints = verified_footprints();
    let mut inv = GuardInventory::new();
    inv.insert(GUARD_SITE, vec![Guard::GuardBounds { index: I, length: N }]);

    let proposal = GuardHoistProposal {
        inst: GUARD_SITE,
        guard: Guard::GuardBounds { index: I, length: N },
        header: HEADER,
        pre_header: PRE_HEADER,
        validated_epoch: EPOCH,
    };
    let c = ctx(&f, &effects, &facts, Some(&footprints), &registry, &epochs, &inv);
    let err = verify_guard_hoist(&c, &proposal).unwrap_err();
    assert_eq!(
        refusal_category(&err),
        "operand_not_available",
        "a bounds guard on the induction variable is not loop-invariant"
    );
    assert!(err.to_string().contains("does not dominate"), "{}", err);

    // And the producer never even proposes it.
    let hoister = GuardHoister::new(EPOCH);
    assert!(
        hoister.propose(&f, &inv).is_empty(),
        "the producer's pre-filter drops it too"
    );
}

/// The classic unsound-LICM shape: the receiver is defined in one arm of a
/// diamond that precedes the loop, so it does not dominate the pre-header
/// even though its `loop_depth` is 0.
///
/// The producer's cheap filter ("defined outside the loop") lets it through
/// — which is exactly why the verifier's dominance leg exists. It refuses.
#[test]
fn a_guard_on_a_sibling_block_value_is_refused_for_dominance() {
    let mut f = typed_array_loop();
    // Redefine the receiver inside a new block b4 that sits between the
    // entry and the pre-header, on one arm of a diamond only.
    f.blocks.insert(BlockId(4), vec![InstId(20), InstId(21)]);
    f.insts.insert(InstId(20), PcOp::Const { val: PcConst::Int(1) }); // v30: cond
    f.insts.insert(InstId(21), PcOp::Param { idx: 1 }); // v31: the sibling receiver
    f.value_defs
        .insert(ValueId(30), ValueDefinition::Instruction(InstId(20)));
    f.value_defs
        .insert(ValueId(31), ValueDefinition::Instruction(InstId(21)));
    f.terminators.insert(
        BlockId(0),
        Terminator::CondBranch { cond: ValueId(30), then: BlockId(4), r#else: BlockId(5) },
    );
    f.terminators.insert(BlockId(4), Terminator::Jump { target: BlockId(5) });
    f.blocks.insert(BlockId(5), vec![]);
    f.terminators.insert(BlockId(5), Terminator::Jump { target: HEADER });

    let effects = refined_effects(&f);
    let mut facts = FactSet::new();
    facts.admit(&Fact::NonNull(ValueId(31)));
    facts.admit(&Fact::ShapeFact(ValueId(31), SHAPE));
    let registry = covering_registry();
    let epochs = current_epochs();
    let footprints = verified_footprints();
    let mut inv = GuardInventory::new();
    inv.insert(
        GUARD_SITE,
        vec![Guard::GuardShape { receiver: ValueId(31), expected_shape: SHAPE }],
    );

    let out = run(&f, &effects, &facts, Some(&footprints), &registry, &epochs, &inv);
    assert_eq!(out.len(), 1, "the producer proposes it: the filter is cheap");
    let err = out[0].as_ref().unwrap_err();
    assert_eq!(
        refusal_category(err),
        "operand_not_available",
        "a value defined in a sibling block does not dominate the pre-header"
    );
    assert!(err.to_string().contains("does not dominate"), "{}", err);
}

// ---------------------------------------------------------------------------
// B — NEGATIVE: effect / invalidation
// ---------------------------------------------------------------------------

/// A body store to the guarded receiver itself changes the very property
/// the guard checks. The invalidation leg refuses.
#[test]
fn a_body_store_to_the_guarded_receiver_is_refused() {
    let mut f = typed_array_loop();
    // Insert `o.x = v` into the body, after the guard site.
    f.blocks.insert(
        BODY,
        vec![GUARD_SITE, InstId(7), InstId(30), InstId(8), InstId(9), InstId(10)],
    );
    f.insts.insert(
        InstId(30),
        PcOp::StoreElem { arr: RECEIVER, idx: ValueId(2), val: ValueId(10) },
    );
    f.value_defs
        .insert(ValueId(40), ValueDefinition::Instruction(InstId(30)));

    let effects = effect_table(&f);
    let facts = shape_facts();
    let registry = covering_registry();
    let epochs = current_epochs();
    let footprints = verified_footprints();
    let inv = shape_inventory();

    let out = run(&f, &effects, &facts, Some(&footprints), &registry, &epochs, &inv);
    assert_eq!(out.len(), 1);
    let err = out[0].as_ref().unwrap_err();
    assert_eq!(
        refusal_category(err),
        "body_invalidates_subject",
        "a store to the receiver kills the shape fact"
    );
}

/// A body store to a *different* array with no `NoAlias` witness and no
/// verified footprint: the coarse rule says "may alias", so the alias leg
/// refuses. This is the fail-closed default, not a corner case.
#[test]
fn an_unwitnessed_alias_in_the_body_is_refused() {
    let f = typed_array_loop();
    // Unrefined effects: the store looks like it may throw and call user
    // code, so its footprint cannot be leaned on either.
    let effects = effect_table(&f);
    let facts = shape_facts();
    let registry = covering_registry();
    let epochs = current_epochs();
    let footprints = verified_footprints();
    let inv = shape_inventory();

    let out = run(&f, &effects, &facts, Some(&footprints), &registry, &epochs, &inv);
    assert_eq!(out.len(), 1);
    let err = out[0].as_ref().unwrap_err();
    assert_eq!(
        refusal_category(err),
        "alias_unwitnessed",
        "a store through a possibly-aliasing base is not cleared"
    );
    assert!(err.to_string().contains("NoAlias"), "{}", err);
}

/// A `GuardNoReentry` depends on the body never re-entering. One call in
/// the body refuses it — the effect barrier leg.
#[test]
fn a_reentry_guard_is_refused_when_the_body_calls() {
    let mut f = typed_array_loop();
    f.blocks.insert(
        BODY,
        vec![GUARD_SITE, InstId(7), InstId(40), InstId(8), InstId(9), InstId(10)],
    );
    f.insts.insert(
        InstId(40),
        PcOp::Call { callee: RECEIVER, args: vec![ValueId(9)] },
    );
    f.value_defs
        .insert(ValueId(41), ValueDefinition::Instruction(InstId(40)));

    let effects = effect_table(&f);
    let facts = shape_facts();
    let registry = covering_registry();
    let epochs = current_epochs();
    let footprints = verified_footprints();
    let mut inv = GuardInventory::new();
    inv.insert(GUARD_SITE, vec![Guard::GuardNoReentry]);

    let out = run(&f, &effects, &facts, Some(&footprints), &registry, &epochs, &inv);
    assert_eq!(out.len(), 1);
    let err = out[0].as_ref().unwrap_err();
    assert_eq!(refusal_category(err), "body_effect_barrier");
    assert!(err.to_string().contains("user-code"), "{}", err);
}

/// A `GuardGcSafe` depends on the body never moving the heap. An allocation
/// in the body refuses it — but only after the nullness obligation on the
/// same receiver has been cleared, so the effects are refined first.
#[test]
fn a_gc_safe_guard_is_refused_when_the_body_allocates() {
    let mut f = typed_array_loop();
    f.blocks.insert(
        BODY,
        vec![GUARD_SITE, InstId(7), InstId(41), InstId(8), InstId(9), InstId(10)],
    );
    f.insts.insert(InstId(41), PcOp::Alloc { size: ValueId(3) });
    f.value_defs
        .insert(ValueId(42), ValueDefinition::Instruction(InstId(41)));

    let effects = refined_effects(&f);
    let facts = shape_facts();
    let registry = covering_registry();
    let epochs = current_epochs();
    let footprints = verified_footprints();
    let mut inv = GuardInventory::new();
    inv.insert(GUARD_SITE, vec![Guard::GuardGcSafe { ptr: RECEIVER }]);

    let out = run(&f, &effects, &facts, Some(&footprints), &registry, &epochs, &inv);
    assert_eq!(out.len(), 1);
    let err = out[0].as_ref().unwrap_err();
    assert_eq!(refusal_category(err), "body_effect_barrier");
    assert!(err.to_string().contains("gc"), "{}", err);
}

/// Moving a trap earlier must not preempt an effect the original order
/// performs. An observable instruction *before* the guard site on iteration
/// 1 refuses the hoist even when every other leg is clean.
#[test]
fn an_observable_effect_before_the_guard_refuses_the_hoist() {
    let mut f = typed_array_loop();
    // A call at the very top of the body, before the guard site.
    f.blocks.insert(
        BODY,
        vec![InstId(50), GUARD_SITE, InstId(7), InstId(8), InstId(9), InstId(10)],
    );
    f.insts.insert(
        InstId(50),
        PcOp::Call { callee: RECEIVER, args: vec![ValueId(2)] },
    );
    f.value_defs
        .insert(ValueId(51), ValueDefinition::Instruction(InstId(50)));

    let effects = effect_table(&f);
    let facts = shape_facts();
    let registry = covering_registry();
    let epochs = current_epochs();
    let footprints = verified_footprints();
    let inv = shape_inventory();

    let out = run(&f, &effects, &facts, Some(&footprints), &registry, &epochs, &inv);
    assert_eq!(out.len(), 1);
    let err = out[0].as_ref().unwrap_err();
    assert_eq!(
        refusal_category(err),
        "blocking_effect_on_path",
        "an early trap must not preempt an observable effect"
    );
}

// ---------------------------------------------------------------------------
// C — NEGATIVE: recipe / key / epoch / registry / structure
// ---------------------------------------------------------------------------

/// A dynamic property key cannot be proven stable across iterations.
#[test]
fn a_dynamic_property_key_is_refused() {
    let f = typed_array_loop();
    let effects = refined_effects(&f);
    let facts = shape_facts();
    let registry = covering_registry();
    let epochs = current_epochs();
    let footprints = verified_footprints();
    let mut inv = GuardInventory::new();
    inv.insert(
        GUARD_SITE,
        vec![Guard::GuardOwnProperty { receiver: RECEIVER, key: PropertyKey::Dynamic }],
    );

    let out = run(&f, &effects, &facts, Some(&footprints), &registry, &epochs, &inv);
    assert_eq!(out.len(), 1);
    assert_eq!(
        refusal_category(out[0].as_ref().unwrap_err()),
        "dynamic_key"
    );
}

/// The C1 re-check point: a recipe validated at an epoch that has moved is
/// stale, and a stale guard is never hoisted.
#[test]
fn a_stale_epoch_is_refused() {
    let f = typed_array_loop();
    let effects = refined_effects(&f);
    let facts = shape_facts();
    let registry = covering_registry();
    let mut epochs = current_epochs();
    epochs.insert(SHAPE, EPOCH + 1); // the world moved on
    let footprints = verified_footprints();
    let inv = shape_inventory();

    let out = run(&f, &effects, &facts, Some(&footprints), &registry, &epochs, &inv);
    assert_eq!(out.len(), 1);
    let err = out[0].as_ref().unwrap_err();
    assert_eq!(refusal_category(err), "stale_epoch");
    assert!(err.to_string().contains("epoch"), "{}", err);
}

/// An under-registered runtime fails closed: a dependency no trigger can
/// retract is not a dependency we may rely on across a loop.
#[test]
fn an_uncovered_invalidation_key_is_refused() {
    let f = typed_array_loop();
    let effects = refined_effects(&f);
    let facts = shape_facts();
    let registry = InvalidationRegistry::new(); // registers nothing
    let epochs = current_epochs();
    let footprints = verified_footprints();
    let inv = shape_inventory();

    let out = run(&f, &effects, &facts, Some(&footprints), &registry, &epochs, &inv);
    assert_eq!(out.len(), 1);
    assert_eq!(
        refusal_category(out[0].as_ref().unwrap_err()),
        "uncovered_invalidation"
    );
}

/// A proposal naming a guard the recipe does not carry is forged and inert.
#[test]
fn a_forged_guard_proposal_is_refused() {
    let f = typed_array_loop();
    let effects = refined_effects(&f);
    let facts = shape_facts();
    let registry = covering_registry();
    let epochs = current_epochs();
    let footprints = verified_footprints();
    let inv = shape_inventory();

    let forged = GuardHoistProposal {
        inst: GUARD_SITE,
        guard: Guard::GuardNoReentry, // not in the recipe
        header: HEADER,
        pre_header: PRE_HEADER,
        validated_epoch: EPOCH,
    };
    let c = ctx(&f, &effects, &facts, Some(&footprints), &registry, &epochs, &inv);
    let err = verify_guard_hoist(&c, &forged).unwrap_err();
    assert_eq!(refusal_category(&err), "guard_not_in_recipe");
}

/// A proposal naming an instruction the function does not have.
#[test]
fn a_proposal_for_an_unknown_instruction_is_refused() {
    let f = typed_array_loop();
    let effects = refined_effects(&f);
    let facts = shape_facts();
    let registry = covering_registry();
    let epochs = current_epochs();
    let footprints = verified_footprints();
    let inv = shape_inventory();

    let stale = GuardHoistProposal {
        inst: InstId(999),
        guard: Guard::GuardShape { receiver: RECEIVER, expected_shape: SHAPE },
        header: HEADER,
        pre_header: PRE_HEADER,
        validated_epoch: EPOCH,
    };
    let c = ctx(&f, &effects, &facts, Some(&footprints), &registry, &epochs, &inv);
    let err = verify_guard_hoist(&c, &stale).unwrap_err();
    assert_eq!(refusal_category(&err), "unknown_instruction");
}

/// A loop header with two predecessors from outside the body has no single
/// pre-header, so nothing may be hoisted out of it.
#[test]
fn a_loop_without_a_unique_pre_header_is_refused() {
    let mut f = typed_array_loop();
    // Give the header a second outside predecessor.
    f.blocks.insert(BlockId(6), vec![InstId(60)]);
    f.insts.insert(InstId(60), PcOp::Const { val: PcConst::Int(0) });
    f.value_defs
        .insert(ValueId(61), ValueDefinition::Instruction(InstId(60)));
    f.terminators.insert(BlockId(6), Terminator::Jump { target: HEADER });

    let effects = refined_effects(&f);
    let facts = shape_facts();
    let registry = covering_registry();
    let epochs = current_epochs();
    let footprints = verified_footprints();
    let inv = shape_inventory();

    // The producer refuses to propose (no unique pre-header); drive the
    // verifier directly with a hand-made proposal to prove the leg.
    let proposal = shape_proposal();
    let c = ctx(&f, &effects, &facts, Some(&footprints), &registry, &epochs, &inv);
    let err = verify_guard_hoist(&c, &proposal).unwrap_err();
    assert_eq!(refusal_category(&err), "no_unique_pre_header");
    // And the producer proposes nothing at all.
    let hoister = GuardHoister::new(EPOCH);
    assert!(hoister.propose(&f, &inv).is_empty());
}

/// A known footprint attached to an instruction whose effect is observable
/// proves nothing: the effect gate is re-checked, so the coarse rule stands
/// and the hoist is refused. A footprint may never bypass an effect clause.
#[test]
fn a_footprint_never_bypasses_an_effect_clause() {
    let f = typed_array_loop();
    // Unrefined effects (the store may throw / call user code) but a table
    // that *claims* a known footprint for it anyway.
    let mut effects = effect_table(&f);
    let mut store = effects.get(&InstId(9)).unwrap().clone();
    store = store.with_footprint(Footprint::known(
        std::collections::BTreeSet::new(),
        [FootprintRegion::Lease(LeaseInterval {
            base: ARR,
            start: 0,
            end: 64,
        })]
        .into_iter()
        .collect(),
        EPOCH as u64,
    ));
    effects.insert(InstId(9), store);

    let facts = shape_facts();
    let registry = covering_registry();
    let epochs = current_epochs();
    let footprints = verified_footprints();
    let inv = shape_inventory();

    let out = run(&f, &effects, &facts, Some(&footprints), &registry, &epochs, &inv);
    assert_eq!(out.len(), 1);
    assert_eq!(
        refusal_category(out[0].as_ref().unwrap_err()),
        "alias_unwitnessed",
        "the gated footprint proves nothing, so the coarse rule stands"
    );
}

/// With no footprint table at all the coarse relation stands: the same
/// fixture the positive test admits is refused.
#[test]
fn without_a_verified_table_the_coarse_relation_stands() {
    let f = typed_array_loop();
    let effects = refined_effects(&f);
    let facts = shape_facts();
    let registry = covering_registry();
    let epochs = current_epochs();
    let inv = shape_inventory();

    let out = run(&f, &effects, &facts, None, &registry, &epochs, &inv);
    assert_eq!(out.len(), 1);
    assert_eq!(
        refusal_category(out[0].as_ref().unwrap_err()),
        "alias_unwitnessed"
    );
}

// ---------------------------------------------------------------------------
// D — POSITIVE: admission
// ---------------------------------------------------------------------------

/// The real case: a loop-invariant shape guard on a receiver, a body whose
/// only write is a typed-array store whose verified DORADD footprint proves
/// it touches a different object's data bytes.
#[test]
fn a_loop_invariant_shape_guard_is_admitted() {
    let f = typed_array_loop();
    let effects = refined_effects(&f);
    let facts = shape_facts();
    let registry = covering_registry();
    let epochs = current_epochs();
    let footprints = verified_footprints();
    let inv = shape_inventory();

    let out = run(&f, &effects, &facts, Some(&footprints), &registry, &epochs, &inv);
    assert_eq!(out.len(), 1);
    let admission = out[0]
        .as_ref()
        .expect("the hoist is admitted when every leg is proven");

    // The legs are recorded and auditable, not merely asserted.
    assert_eq!(admission.legs.header, HEADER);
    assert_eq!(admission.legs.pre_header, PRE_HEADER);
    assert!(admission.legs.dominated_operands.contains(&RECEIVER));
    assert!(admission
        .legs
        .surviving_facts
        .contains(&Fact::ShapeFact(RECEIVER, SHAPE)));
    assert!(admission.legs.crossed_insts > 0, "the header's compare was checked");
    assert!(admission.legs.body_insts > 0, "the body was checked");
    assert!(admission
        .legs
        .covered_keys
        .contains(&jx_ir::ir::guards::InvalidationKey::Shape(SHAPE)));
}

/// The admission is a MOVE: the guard leaves the body and runs exactly once
/// at the pre-header. It is never discharged — the count goes from
/// `trip_count` to `1`, never to `0`.
#[test]
fn an_admitted_hoist_moves_the_guard_it_never_discharges_it() {
    let f = typed_array_loop();
    let effects = refined_effects(&f);
    let facts = shape_facts();
    let registry = covering_registry();
    let epochs = current_epochs();
    let footprints = verified_footprints();
    let inv = shape_inventory();

    let hoister = GuardHoister::new(EPOCH);
    let proposals = hoister.propose(&f, &inv);
    assert_eq!(proposals.len(), 1);
    let c = ctx(&f, &effects, &facts, Some(&footprints), &registry, &epochs, &inv);
    assert!(verify_guard_hoist(&c, &proposals[0]).is_ok());

    let trip = 8u64;
    let before = guard_execution_count(&inv, &BTreeMap::new(), trip);
    assert_eq!(before, trip, "the guard runs once per iteration before");

    let (after, hoisted) = apply_hoist(inv, &proposals);
    let after_count = guard_execution_count(&after, &hoisted, trip);
    assert_eq!(after_count, 1, "and exactly once after — never zero");
    assert_eq!(
        hoisted.get(&PRE_HEADER),
        Some(&vec![Guard::GuardShape { receiver: RECEIVER, expected_shape: SHAPE }]),
        "it now runs at the pre-header"
    );
    assert!(
        !after.values().any(|g| !g.is_empty()),
        "the body's recipe lost it"
    );

    // A second pass over the moved image proposes nothing: the guard is no
    // longer in a loop body.
    assert!(hoister.propose(&f, &after).is_empty());
}

/// The alias leg's positive half: a body store through a *different* base is
/// cleared by a witnessed `NoAlias`, with no footprint table at all.
#[test]
fn a_witnessed_no_alias_clears_a_body_store() {
    let mut f = typed_array_loop();
    // Make the receiver an allocation so `NoAlias` is witnessable, and make
    // the body store to a second, distinct allocation.
    f.insts
        .insert(InstId(0), PcOp::Alloc { size: ValueId(3) }); // v1: receiver
    f.insts.insert(InstId(3), PcOp::AllocArray { len: N }); // v4: a
    f.blocks.insert(
        BODY,
        vec![GUARD_SITE, InstId(7), InstId(8), InstId(9), InstId(10)],
    );
    f.insts.insert(
        InstId(9),
        PcOp::TypedArrayStore { arr: ARR, idx: I, val: ValueId(10) },
    );

    let effects = refined_effects(&f);
    let mut facts = shape_facts();
    facts.admit(&Fact::NoAlias(RECEIVER, ARR));
    let registry = covering_registry();
    let epochs = current_epochs();
    let inv = shape_inventory();

    let out = run(&f, &effects, &facts, None, &registry, &epochs, &inv);
    assert_eq!(out.len(), 1);
    let admission = out[0]
        .as_ref()
        .expect("a witnessed NoAlias clears the store");
    assert!(
        admission.legs.alias_witnesses.contains(&(ARR, RECEIVER))
            || admission.legs.alias_witnesses.contains(&(RECEIVER, ARR)),
        "the witness the admission leaned on is named: {:?}",
        admission.legs.alias_witnesses
    );
}

/// The same fixture *without* the witness is refused — the two tests
/// together pin the alias leg in both directions.
#[test]
fn the_same_store_without_the_witness_is_refused() {
    let mut f = typed_array_loop();
    f.insts
        .insert(InstId(0), PcOp::Alloc { size: ValueId(3) });
    f.insts.insert(InstId(3), PcOp::AllocArray { len: N });

    let effects = refined_effects(&f);
    let facts = shape_facts(); // no NoAlias
    let registry = covering_registry();
    let epochs = current_epochs();
    let inv = shape_inventory();

    let out = run(&f, &effects, &facts, None, &registry, &epochs, &inv);
    assert_eq!(out.len(), 1);
    assert_eq!(
        refusal_category(out[0].as_ref().unwrap_err()),
        "alias_unwitnessed"
    );
}

// ---------------------------------------------------------------------------
// E — measurement: the admission delta over corpus-shaped images
// ---------------------------------------------------------------------------

/// A corpus-shaped image: four guard proposals over one loop, of which two
/// are admitted. The census reports the delta and every refusal names its
/// leg — including a dominance refusal the producer's cheap filter would
/// have hidden, which is why it is driven through the verifier directly.
#[test]
fn the_admission_delta_is_measured_over_a_corpus_shaped_image() {
    let f = typed_array_loop();
    let effects = refined_effects(&f);
    let facts = shape_facts();
    let registry = covering_registry();
    let epochs = current_epochs();
    let footprints = verified_footprints();

    // Three guard sites the producer will propose (all operands are defined
    // in the entry block), plus one hand-made dominance refusal.
    let mut inv = GuardInventory::new();
    inv.insert(
        GUARD_SITE,
        vec![
            Guard::GuardShape { receiver: RECEIVER, expected_shape: SHAPE },
            Guard::GuardNotNull { ptr: ARR },
            Guard::GuardNotProxy { receiver: RECEIVER },
            Guard::GuardBounds { index: I, length: N },
        ],
    );

    let hoister = GuardHoister::new(EPOCH);
    let mut proposals = hoister.propose(&f, &inv);
    assert_eq!(proposals.len(), 3, "all three invariant guards are proposed");
    // The bounds guard is dropped by the producer's cheap pre-filter (its
    // index operand is the header φ), so it is driven through the verifier
    // directly: the dominance leg must refuse it on its own.
    proposals.push(GuardHoistProposal {
        inst: GUARD_SITE,
        guard: Guard::GuardBounds { index: I, length: N },
        header: HEADER,
        pre_header: PRE_HEADER,
        validated_epoch: EPOCH,
    });

    let c = ctx(&f, &effects, &facts, Some(&footprints), &registry, &epochs, &inv);
    let (results, stats): (Vec<_>, HoistStats) = verify_guard_hoists(&c, &proposals);

    assert_eq!(stats.proposed, 4);
    assert_eq!(stats.admitted, 2, "the shape and not-proxy guards are admitted");
    assert_eq!(stats.refused, 2);
    assert_eq!(
        stats.refusals.get("operand_not_available").copied(),
        Some(1),
        "the bounds guard is refused for dominance: {:?}",
        stats.refusals
    );
    assert_eq!(
        stats.refusals.get("body_invalidates_subject").copied(),
        Some(1),
        "the not-null guard on the stored array is refused: {:?}",
        stats.refusals
    );
    assert_eq!(stats.admission_per_mille(), 500);
    assert_eq!(results.iter().filter(|r| r.is_ok()).count(), 2);
}

/// A `GuardNotNull` on a pointer the body never writes has no state
/// dependency at all — nullness is immutable in SSA — so it is admitted with
/// an *unrefined* effect table and no footprint table whatsoever. This is
/// the floor case: nothing is proven beyond "the operand is available".
#[test]
fn a_not_null_guard_is_admitted_with_no_footprints_at_all() {
    let mut f = typed_array_loop();
    // A read-only body: no store, so nothing can invalidate anything.
    f.blocks.insert(BODY, vec![GUARD_SITE, InstId(7), InstId(8), InstId(10)]);
    f.insts.remove(&InstId(9));

    let effects = effect_table(&f); // unrefined: the load still "may throw"
    let mut facts = FactSet::new();
    facts.admit(&Fact::NonNull(RECEIVER));
    let registry = covering_registry();
    let epochs = current_epochs();
    let mut inv = GuardInventory::new();
    inv.insert(GUARD_SITE, vec![Guard::GuardNotNull { ptr: RECEIVER }]);

    let out = run(&f, &effects, &facts, None, &registry, &epochs, &inv);
    assert_eq!(out.len(), 1);
    assert!(
        out[0].is_ok(),
        "nullness cannot be invalidated by a read-only body: {:?}",
        out[0].as_ref().err()
    );
}

/// The guard-kind census of an inventory, for the corpus report.
#[test]
fn the_inventory_census_names_every_guard_kind() {
    let mut inv = GuardInventory::new();
    inv.insert(
        GUARD_SITE,
        vec![
            Guard::GuardShape { receiver: RECEIVER, expected_shape: SHAPE },
            Guard::GuardNotNull { ptr: RECEIVER },
            Guard::GuardArrayKind {
                receiver: ARR,
                expected_kind: ElemKind::PackedFloat64,
            },
        ],
    );
    let census = jx_ir::ir::pcssa::hoist::inventory_census(&inv);
    assert_eq!(census.get("Shape").copied(), Some(1));
    assert_eq!(census.get("NotNull").copied(), Some(1));
    assert_eq!(census.get("ArrayKind").copied(), Some(1));
}