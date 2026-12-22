//! Property-Guard Verifier — BASELINE C2 / finding F3 (`src/verify/property_guards.rs`).
//!
//! Independent re-check of the guard recipes behind specialized property
//! accesses. The producer (`ic::guard_recipes`, or a T2 transform emitting
//! `ir::pcssa::ops::PcPropertyOp`) claims a fast path; this module — not the
//! producer — confirms the claim is admissible.
//!
//! Checks, in order:
//! 1. **UnsoundTerminal** (F3) — a direct-offset terminal whose guard set
//!    does not license it. A shape fact alone never licenses a raw slot
//!    load: the getter on the prototype, the reconfigured descriptor and the
//!    unknown call all have to be ruled out by guards that are actually
//!    emitted.
//! 2. **MissingGuard** — a direct-offset terminal missing one required guard.
//! 3. **MalformedRecipe** — an IC-level recipe that fails its own structural
//!    verification (ordering, duplicates, receiver agreement, empty chain,
//!    dynamic key).
//! 4. **UncoveredInvalidation** — a dependency no registered
//!    `InvalidationTrigger` covers. A specialized access nothing can retract
//!    is a stale access waiting to happen.
//! 5. **StaleEpoch** — a cached entry validated at a prototype epoch that has
//!    since moved.
//!
//! Deterministic: recipes are checked in the order given, and every error
//! names the instruction it belongs to.

use crate::ic::guard_recipes::{
    pcssa_recipe_invalidation_keys, pcssa_recipe_missing_guards, GuardBook, PropertyGuardKind,
    PropertyGuardRecipe, REQUIRED_DIRECT_GUARDS,
};
use crate::ir::guards::{InvalidationKey, InvalidationRegistry};
use crate::ir::pcssa::ids::InstId;
use crate::ir::pcssa::ops::{GuardRecipe, PcPropertyOp};
use crate::ir::pcssa::ops::TerminalAction;
use crate::ssa::ShapeId;
use std::fmt;

/// A property-guard violation found by the verifier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PropertyGuardError {
    /// A direct-offset terminal behind a guard set that does not license it.
    UnsoundTerminal { inst: InstId },
    /// A direct-offset terminal missing a required guard.
    MissingGuard {
        inst: InstId,
        guard: PropertyGuardKind,
    },
    /// An IC-level recipe that is not well-formed.
    MalformedRecipe {
        inst: InstId,
        reason: crate::ic::guard_recipes::RecipeError,
    },
    /// A dependency no registered invalidation trigger covers.
    UncoveredInvalidation {
        inst: InstId,
        key: InvalidationKey,
    },
    /// A cached entry validated at a prototype epoch that has since moved.
    StaleEpoch { inst: InstId, shape: ShapeId },
}

impl fmt::Display for PropertyGuardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PropertyGuardError::UnsoundTerminal { inst } => write!(
                f,
                "InstId({}) direct-offset terminal is not licensed by its guard set (F3)",
                inst.0
            ),
            PropertyGuardError::MissingGuard { inst, guard } => write!(
                f,
                "InstId({}) direct-offset terminal missing required guard {}",
                inst.0,
                guard.name()
            ),
            PropertyGuardError::MalformedRecipe { inst, reason } => {
                write!(f, "InstId({}) malformed guard recipe: {}", inst.0, reason)
            }
            PropertyGuardError::UncoveredInvalidation { inst, key } => write!(
                f,
                "InstId({}) dependency {:?} has no registered invalidation trigger",
                inst.0, key
            ),
            PropertyGuardError::StaleEpoch { inst, shape } => write!(
                f,
                "InstId({}) cached entry for shape {} was validated at a stale prototype epoch",
                inst.0, shape.0
            ),
        }
    }
}

impl std::error::Error for PropertyGuardError {}

/// True when a PC-SSA terminal reads or writes a raw object slot.
fn is_direct_offset(t: &TerminalAction) -> bool {
    matches!(
        t,
        TerminalAction::LoadOffset { .. } | TerminalAction::StoreOffset { .. }
    )
}

/// Verify one PC-SSA guard recipe: terminal soundness, guard coverage and
/// invalidation coverage.
///
/// This is the check the backend lowering and the packager both run before a
/// recipe reaches emitted code. `registry` is the set of invalidation
/// triggers the runtime can actually deliver.
pub fn verify_recipe(
    inst: InstId,
    recipe: &GuardRecipe,
    registry: &InvalidationRegistry,
) -> Result<(), PropertyGuardError> {
    if is_direct_offset(&recipe.terminal) {
        for guard in pcssa_recipe_missing_guards(recipe) {
            return Err(PropertyGuardError::MissingGuard { inst, guard });
        }
    }
    for key in pcssa_recipe_invalidation_keys(recipe) {
        if !registry.covers(&key) {
            return Err(PropertyGuardError::UncoveredInvalidation { inst, key });
        }
    }
    Ok(())
}

/// Verify one IC-level guard recipe against the same three rules, plus its
/// own structural verification.
pub fn verify_ic_recipe(
    inst: InstId,
    recipe: &PropertyGuardRecipe,
    registry: &InvalidationRegistry,
) -> Result<(), PropertyGuardError> {
    match recipe.verify() {
        // A terminal the guard set does not license is finding F3, and it is
        // reported as such rather than as a generic structural failure.
        Err(reason) if reason.is_terminal_licensing() => {
            Err(PropertyGuardError::UnsoundTerminal { inst })
        }
        Err(reason) => Err(PropertyGuardError::MalformedRecipe { inst, reason }),
        Ok(()) => {
            for key in recipe.invalidation_keys() {
                if !registry.covers(&key) {
                    return Err(PropertyGuardError::UncoveredInvalidation { inst, key });
                }
            }
            Ok(())
        }
    }
}

/// Verify every recipe a guard book caches, in learn order.
pub fn verify_guard_book(
    inst: InstId,
    book: &GuardBook,
    registry: &InvalidationRegistry,
) -> Result<(), PropertyGuardError> {
    for (shape, recipe) in book.recipes() {
        verify_ic_recipe(inst, recipe, registry)?;
        // A cached entry validated at an older prototype epoch is stale even
        // when its recipe is well-formed: the world it described has moved.
        match book.entry_for(shape) {
            Some(e) if !e.epoch.is_current() => {
                return Err(PropertyGuardError::StaleEpoch { inst, shape })
            }
            _ => {}
        }
    }
    Ok(())
}

/// Verify every property op's recipe, in the order given.
///
/// `PcPropertyOp` is the op form T2 emits; each carries the `GuardRecipe`
/// the backend would lower, so this is the last gate before emission.
pub fn verify_property_ops(
    ops: &[PcPropertyOp],
    registry: &InvalidationRegistry,
) -> Result<(), PropertyGuardError> {
    for op in ops {
        verify_recipe(op.inst(), op.recipe(), registry)?;
    }
    Ok(())
}

/// A registry holding every trigger the engine implements today, for
/// callers that want the permissive check.
pub fn full_registry() -> InvalidationRegistry {
    InvalidationRegistry::full()
}

/// The required IC-level guard set, re-exported so a caller does not have to
/// reach into the IC module to state the requirement.
pub const REQUIRED_GUARDS: &[PropertyGuardKind] = REQUIRED_DIRECT_GUARDS;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ic::guard_recipes::{
        GuardFact, GuardTerminal, HelperId, PropertyGuard, REQUIRED_PCSSA_DIRECT_GUARDS,
    };
    use crate::ir::pcssa::ids::ValueId;
    use crate::ir::pcssa::ops::{Guard as PcssaGuard, PropertyKey as OpsPropertyKey};
    use crate::ir::guards::InvalidationTrigger;
    use crate::ssa::ShapeId;

    fn v(n: u32) -> ValueId {
        ValueId(n)
    }

    fn inst(n: u32) -> InstId {
        InstId(n)
    }

    /// A registry that covers every shape/prototype/descriptor dependency
    /// the test recipes name.
    fn covering_registry() -> InvalidationRegistry {
        let mut r = InvalidationRegistry::new();
        for s in [ShapeId(7), ShapeId(3), ShapeId(1)] {
            r.register(InvalidationTrigger::ProtoMutation { shape: s });
        }
        r.register(InvalidationTrigger::ShapeTransition { shape: ShapeId(7) });
        r.register(InvalidationTrigger::PropertyDelete { shape: ShapeId(7) });
        r.register(InvalidationTrigger::DescriptorChange { shape: ShapeId(7) });
        // A world change retracts every specialization, which is what covers
        // the `NoUnknownCall` dependency — no runtime event retracts it.
        r.register(InvalidationTrigger::WorldChange);
        r
    }

    fn good_recipe() -> crate::ic::guard_recipes::PropertyGuardRecipe {
        crate::ic::guard_recipes::PropertyGuardRecipe::property_load(
            v(1),
            ShapeId(7),
            vec![ShapeId(7), ShapeId(3), ShapeId(1)],
            crate::ir::pcssa::effects::PropertyKey::Static(2),
            24,
            99,
        )
    }

    fn pcssa_recipe() -> GuardRecipe {
        good_recipe().to_pcssa().expect("projects")
    }

    // --- PC-SSA recipe checks ---

    #[test]
    fn a_fully_guarded_pcssa_recipe_passes() {
        let r = covering_registry();
        assert_eq!(verify_recipe(inst(1), &pcssa_recipe(), &r), Ok(()));
    }

    #[test]
    fn the_pcssa_builtin_property_load_is_rejected_for_a_missing_guard() {
        // `GuardRecipe::property_load` omits `GuardNoReentry`, so the C2
        // required set is not met and the verifier fails closed.
        let builtin = GuardRecipe::property_load(
            v(1),
            ShapeId(7),
            0,
            OpsPropertyKey::Static(2),
            24,
            99,
        );
        let r = covering_registry();
        assert_eq!(
            verify_recipe(inst(1), &builtin, &r),
            Err(PropertyGuardError::MissingGuard {
                inst: inst(1),
                guard: PropertyGuardKind::NoUnknownCall,
            })
        );
    }

    #[test]
    fn an_uncovered_dependency_is_rejected_even_when_the_guards_are_complete() {
        // Every required guard is present; the runtime has registered no
        // prototype-mutation trigger, so nothing could retract the access.
        let r = InvalidationRegistry::new();
        assert_eq!(
            verify_recipe(inst(2), &pcssa_recipe(), &r),
            Err(PropertyGuardError::UncoveredInvalidation {
                inst: inst(2),
                key: InvalidationKey::Shape(ShapeId(7)),
            })
        );
    }

    #[test]
    fn a_fallback_pcssa_recipe_has_no_dependencies_to_cover() {
        // A recipe with no guards and a non-offset terminal names nothing.
        let r = GuardRecipe {
            guards: Vec::new(),
            terminal: TerminalAction::CallDirect {
                callee: v(1),
                args: vec![],
            },
            deopt_continuation: 1,
        };
        assert_eq!(verify_recipe(inst(3), &r, &InvalidationRegistry::new()), Ok(()));
    }

    // --- IC-level recipe checks ---

    #[test]
    fn a_well_formed_ic_recipe_passes() {
        let r = covering_registry();
        assert_eq!(verify_ic_recipe(inst(4), &good_recipe(), &r), Ok(()));
    }

    #[test]
    fn an_unsound_ic_terminal_is_rejected_with_every_fact_proven() {
        // F3: drop the stable-descriptor guard. The recipe still names a
        // shape, a chain and an own property — and still must not load a raw
        // slot.
        let mut bad = good_recipe();
        bad.guards
            .retain(|g| g.kind() != PropertyGuardKind::StableDescriptor);
        let r = covering_registry();
        assert_eq!(
            verify_ic_recipe(inst(5), &bad, &r),
            Err(PropertyGuardError::UnsoundTerminal { inst: inst(5) })
        );
    }

    #[test]
    fn a_structurally_malformed_ic_recipe_is_rejected_before_anything_else() {
        // An ordering violation is a defect in the guards themselves, not in
        // what the terminal is licensed to do, so it is reported as a
        // malformed recipe rather than as an unsound terminal.
        let bad = crate::ic::guard_recipes::PropertyGuardRecipe {
            guards: vec![
                PropertyGuard::prototype_deps(v(1), vec![ShapeId(7)]),
                PropertyGuard::NonNull { receiver: v(1) },
                PropertyGuard::ExactShape {
                    receiver: v(1),
                    shape: ShapeId(7),
                },
                PropertyGuard::OwnDataProperty {
                    receiver: v(1),
                    key: crate::ir::pcssa::effects::PropertyKey::Static(2),
                },
                PropertyGuard::StableDescriptor {
                    receiver: v(1),
                    key: crate::ir::pcssa::effects::PropertyKey::Static(2),
                },
                PropertyGuard::NoUnknownCall,
            ],
            terminal: GuardTerminal::DirectOffsetLoad {
                base: v(1),
                offset: 8,
            },
            deopt_continuation: 1,
        };
        let r = covering_registry();
        match verify_ic_recipe(inst(6), &bad, &r) {
            Err(PropertyGuardError::MalformedRecipe { inst: i, .. }) => assert_eq!(i, inst(6)),
            other => panic!("expected MalformedRecipe, got {:?}", other),
        }
    }

    #[test]
    fn an_under_guarded_terminal_is_reported_as_unsound_not_malformed() {
        // One guard is present and the terminal is a raw slot load: the
        // defect is that the guard set does not license it (F3), which is a
        // different diagnosis from a malformed guard list.
        let bad = crate::ic::guard_recipes::PropertyGuardRecipe {
            guards: vec![PropertyGuard::NonNull { receiver: v(1) }],
            terminal: GuardTerminal::DirectOffsetLoad {
                base: v(1),
                offset: 8,
            },
            deopt_continuation: 1,
        };
        let r = covering_registry();
        assert_eq!(
            verify_ic_recipe(inst(14), &bad, &r),
            Err(PropertyGuardError::UnsoundTerminal { inst: inst(14) })
        );
    }

    #[test]
    fn a_dynamic_key_recipe_is_rejected_as_malformed() {
        let bad = crate::ic::guard_recipes::PropertyGuardRecipe::property_load(
            v(1),
            ShapeId(7),
            vec![ShapeId(7)],
            crate::ir::pcssa::effects::PropertyKey::Dynamic,
            24,
            1,
        );
        let r = covering_registry();
        assert!(matches!(
            verify_ic_recipe(inst(7), &bad, &r),
            Err(PropertyGuardError::MalformedRecipe { .. })
        ));
    }

    #[test]
    fn a_helper_fallback_recipe_passes_with_an_empty_registry() {
        let h = crate::ic::guard_recipes::PropertyGuardRecipe::helper_fallback(
            HelperId::GetProperty,
            1,
        );
        assert_eq!(
            verify_ic_recipe(inst(8), &h, &InvalidationRegistry::new()),
            Ok(())
        );
    }

    // --- guard book checks ---

    #[test]
    fn a_fresh_guard_book_passes() {
        let mut book = GuardBook::new();
        assert!(book.learn(ShapeId(7), good_recipe()));
        let r = covering_registry();
        assert_eq!(verify_guard_book(inst(9), &book, &r), Ok(()));
    }

    #[test]
    fn a_stale_epoch_entry_is_rejected() {
        let mut book = GuardBook::new();
        book.learn(ShapeId(7), good_recipe());
        let live = crate::ir::guards::GuardEpoch::current(ShapeId(7));
        book.insert(crate::ic::guard_recipes::GuardEntry {
            shape: ShapeId(8),
            recipe: good_recipe(),
            epoch: crate::ir::guards::GuardEpoch::new(ShapeId(8), live.epoch.wrapping_add(1)),
        });
        let r = covering_registry();
        assert_eq!(
            verify_guard_book(inst(10), &book, &r),
            Err(PropertyGuardError::StaleEpoch {
                inst: inst(10),
                shape: ShapeId(8),
            })
        );
    }

    #[test]
    fn an_empty_guard_book_passes() {
        let book = GuardBook::new();
        assert_eq!(
            verify_guard_book(inst(11), &book, &InvalidationRegistry::new()),
            Ok(())
        );
    }

    // --- property op checks ---

    #[test]
    fn property_ops_are_verified_in_order() {
        let r = covering_registry();
        let ops: Vec<PcPropertyOp> = (0..3)
            .map(|i| {
                good_recipe()
                    .to_pc_property_op(inst(i), v(1), crate::ir::pcssa::effects::PropertyKey::Static(2), None)
                    .expect("projects")
            })
            .collect();
        assert_eq!(verify_property_ops(&ops, &r), Ok(()));

        // Corrupt the middle one: the error names that instruction.
        let mut bad = ops.clone();
        bad[1] = PcPropertyOp::GetProperty {
            inst: inst(1),
            receiver: v(1),
            key: OpsPropertyKey::Static(2),
            recipe: GuardRecipe::property_load(v(1), ShapeId(7), 0, OpsPropertyKey::Static(2), 24, 99),
        };
        assert_eq!(
            verify_property_ops(&bad, &r),
            Err(PropertyGuardError::MissingGuard {
                inst: inst(1),
                guard: PropertyGuardKind::NoUnknownCall,
            })
        );
    }

    #[test]
    fn required_guard_sets_are_stated_once() {
        // The IC-level set has six entries; the PC-SSA set has five because
        // `StableDescriptor` folds into `GuardOwnProperty`.
        assert_eq!(REQUIRED_GUARDS.len(), 6);
        assert_eq!(REQUIRED_PCSSA_DIRECT_GUARDS.len(), 5);
        assert!(REQUIRED_GUARDS.contains(&PropertyGuardKind::StableDescriptor));
        assert!(!REQUIRED_PCSSA_DIRECT_GUARDS.contains(&PropertyGuardKind::StableDescriptor));
    }

    #[test]
    fn error_display_names_the_instruction_and_the_defect() {
        let e = PropertyGuardError::UnsoundTerminal { inst: inst(12) };
        let s = e.to_string();
        assert!(s.contains("InstId(12)"), "{}", s);
        assert!(s.contains("F3"), "{}", s);

        let e = PropertyGuardError::MissingGuard {
            inst: inst(13),
            guard: PropertyGuardKind::PrototypeDeps,
        };
        assert!(e.to_string().contains("PrototypeDeps"), "{}", e);
    }

    #[test]
    fn guard_facts_are_reported_not_approximated() {
        // The one fact the DPS plan format can name round-trips; the shape
        // fact does not, and that is reported rather than folded onto a
        // neighbouring variant.
        assert_eq!(
            GuardFact::NonNull(1).to_fact_ref(),
            Some(crate::ir::summary::dps::FactRef::NonNull(1))
        );
        assert_eq!(GuardFact::ExactShape(1, 7).to_fact_ref(), None);
    }
}