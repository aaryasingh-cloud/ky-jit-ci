//! Non-instruction value definitions — pc_ssa.md Phase 1, CORRECTION C.
//!
//! The structural verifier's unique-definition invariant is NOT "every
//! `ValueId` is the result of exactly one instruction": parameters, constants,
//! entry definitions (`undefined` / `TDZSentinel`) and internal definitions
//! (`InternalUnreachableValue`) are not ordinary instructions. They get
//! explicit definition kinds here, and the invariant becomes:
//!
//! > Every `ValueId` has exactly one registered definition, and that
//! > definition is either an instruction result or an explicitly registered
//! > non-instruction definition.
//!
//! The dominance verifier must understand where each kind becomes available:
//! parameters and entry definitions at function entry, constants everywhere,
//! internal definitions only on unreachable paths.
//!
//! NOTE (coordination): serde derives here require the ID newtypes in
//! `ids.rs` to derive `Serialize`/`Deserialize` as well (the ids agent's
//! full `IdArena` version does; a bare scaffold without them breaks this
//! derive — see mod.rs coordination note).

use super::ids::{ConstantId, EntryDefId, InstId, InternalDefId, ParamId};

/// The single registered definition of a `ValueId` (pc_ssa.md Correction C).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ValueDefinition {
    /// Result of an ordinary instruction.
    Instruction(InstId),
    /// A function parameter.
    Parameter(ParamId),
    /// A constant-pool entry.
    Constant(ConstantId),
    /// A frontend-supplied entry definition (`var` → `undefined`,
    /// `let`/`const` → `TDZSentinel`).
    EntryDefinition(EntryDefId),
    /// An internal, IR-only definition (e.g. `InternalUnreachableValue`).
    InternalDefinition(InternalDefId),
}

impl ValueDefinition {
    /// Whether this definition is produced by an instruction (as opposed to
    /// being a registered non-instruction definition).
    pub fn is_instruction(&self) -> bool {
        matches!(self, ValueDefinition::Instruction(_))
    }

    /// The instruction that defines the value, if any.
    pub fn as_instruction(&self) -> Option<InstId> {
        match self {
            ValueDefinition::Instruction(i) => Some(*i),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::pcssa::ids::ValueId;
    use std::collections::{HashMap, HashSet};

    #[test]
    fn value_definition_covers_all_five_kinds() {
        let defs = [
            ValueDefinition::Instruction(InstId(1)),
            ValueDefinition::Parameter(ParamId(2)),
            ValueDefinition::Constant(ConstantId(3)),
            ValueDefinition::EntryDefinition(EntryDefId(4)),
            ValueDefinition::InternalDefinition(InternalDefId(5)),
        ];
        // All five kinds are pairwise distinct.
        for i in 0..defs.len() {
            for j in 0..defs.len() {
                assert_eq!(i == j, defs[i] == defs[j], "kinds {i} and {j} must differ iff i != j");
            }
        }
        // Copy + Hash: usable directly as a registry key.
        let set: HashSet<ValueDefinition> = defs.into_iter().collect();
        assert_eq!(set.len(), 5);
        // serde round-trip (artifact format, Phase 9).
        for d in defs {
            let json = serde_json::to_string(&d).unwrap();
            let back: ValueDefinition = serde_json::from_str(&json).unwrap();
            assert_eq!(d, back);
        }
    }

    #[test]
    fn value_definition_registers_exactly_one_def_per_value() {
        // The Correction-C invariant, exercised as a registry: every ValueId
        // maps to exactly one ValueDefinition.
        let mut registry: HashMap<ValueId, ValueDefinition> = HashMap::new();
        let entries = [
            (ValueId(0), ValueDefinition::Parameter(ParamId(0))),
            (ValueId(1), ValueDefinition::EntryDefinition(EntryDefId(0))),
            (ValueId(2), ValueDefinition::Constant(ConstantId(0))),
            (ValueId(3), ValueDefinition::Instruction(InstId(0))),
            (ValueId(4), ValueDefinition::InternalDefinition(InternalDefId(0))),
        ];
        for (v, d) in entries {
            assert!(registry.insert(v, d).is_none(), "duplicate definition for {v:?}");
        }
        assert_eq!(registry.len(), 5);
        assert_eq!(registry[&ValueId(3)], ValueDefinition::Instruction(InstId(0)));
        assert!(registry[&ValueId(3)].is_instruction());
        assert_eq!(registry[&ValueId(3)].as_instruction(), Some(InstId(0)));
        assert!(!registry[&ValueId(0)].is_instruction());
        assert_eq!(registry[&ValueId(0)].as_instruction(), None);
    }
}
