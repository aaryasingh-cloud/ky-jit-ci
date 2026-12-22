//! Fact grammar — the canonical [`Fact`] enum (BASELINE Phase 4.2, FINAL.md §6.1).
//!
//! Every fact is a claim about a PC-SSA [`ValueId`] or [`InstId`]. All payload
//! types are `serde`-serializable, so facts round-trip through bincode into
//! the artifact/proof-package format (C3) and are re-checked by the
//! independent verifier — producer claims are never trusted (A8.4).

use crate::ir::pcssa::effects::PropertyKey;
use crate::ir::pcssa::ids::{InstId, ValueId};
use crate::ir::types::Type;
use crate::ssa::braun::ShapeId;

/// Stable ID of a fact inside a proof package. Allocated monotonically by the
/// fact producer; never reused (same discipline as PC-SSA `IdArena`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct FactId(pub u64);

/// PC-SSA function identity for [`Fact::CallTarget`] (devirtualization target).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct FuncId(pub u32);

/// The object-integrity bits a shape fact's identity covers (ES2023 §19.1.2:
/// `Object.preventExtensions` / `Object.seal` / `Object.freeze`).
///
/// The three builtins are one monotone ladder, exactly as the runtime models
/// them (`src/vm/ops_objects.rs` `vm_object_integrity`, read-only here, sets
/// the per-object `NON_EXTENSIBLE` flag for all three, `configurable = false`
/// for seal and freeze, and `writable = false` for freeze on data properties):
///
/// * `preventExtensions` — no new own property may be added;
/// * `seal` — that, plus every own property is non-configurable;
/// * `freeze` — that, plus every own *data* property is non-writable.
///
/// The load-bearing predicate for the own-property **store** gate is
/// [`ShapeIntegrity::allows_own_store`]: a sealed or merely non-extensible
/// object still accepts a store to an existing writable data property, while a
/// frozen one rejects it (strict mode: `TypeError`; sloppy: silent failure).
/// Modeling the distinction is what keeps the gate from declining stores that
/// the spec still permits.
///
/// `Default` is the extensible state — the ordinary case — and it is
/// deliberately *not* mixed into a shape's realm-stable identity, so an
/// extensible shape keeps exactly the digest its content always had.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, serde::Serialize, serde::Deserialize)]
pub struct ShapeIntegrity {
    /// No new own property can be added (`preventExtensions` and above).
    pub non_extensible: bool,
    /// Every own property is non-configurable (`seal` and above).
    pub sealed: bool,
    /// Every own data property is non-writable (`freeze`).
    pub frozen: bool,
}

impl ShapeIntegrity {
    /// The ordinary state: extensible, configurable, writable.
    pub const EXTENSIBLE: Self = Self {
        non_extensible: false,
        sealed: false,
        frozen: false,
    };

    /// `Object.preventExtensions`: no new own property, existing ones intact.
    pub const NON_EXTENSIBLE: Self = Self {
        non_extensible: true,
        sealed: false,
        frozen: false,
    };

    /// `Object.seal`: non-extensible and every own property non-configurable.
    pub const SEALED: Self = Self {
        non_extensible: true,
        sealed: true,
        frozen: false,
    };

    /// `Object.freeze`: sealed, and every own data property non-writable.
    pub const FROZEN: Self = Self {
        non_extensible: true,
        sealed: true,
        frozen: true,
    };

    /// Whether this is the ordinary extensible state.
    pub fn is_extensible(self) -> bool {
        !self.non_extensible
    }

    /// Whether every own property is non-configurable (seal implies frozen's
    /// configurability, so a frozen object is sealed too).
    pub fn is_sealed(self) -> bool {
        self.sealed || self.frozen
    }

    /// Whether every own data property is non-writable.
    pub fn is_frozen(self) -> bool {
        self.frozen
    }

    /// Whether an own-data-property **store** to an object in this state is
    /// still spec-legal. `false` only for frozen: that is the state whose
    /// direct-offset write would answer a question the spec answers the other
    /// way (audit-parity REPORT §2.4 — VM prints `1`, Metal printed `2`).
    pub fn allows_own_store(self) -> bool {
        !self.frozen
    }

    /// Whether a new own property may be added in this state.
    pub fn allows_own_add(self) -> bool {
        !self.non_extensible
    }

    /// The more restrictive of two states, for monotone composition: a value
    /// frozen on one path and merely sealed on another is frozen for the
    /// region where either could have run.
    pub fn most_restrictive(self, other: Self) -> Self {
        if other.frozen || self.frozen {
            Self::FROZEN
        } else if other.sealed || self.sealed {
            Self::SEALED
        } else if other.non_extensible || self.non_extensible {
            Self::NON_EXTENSIBLE
        } else {
            Self::EXTENSIBLE
        }
    }

    /// The state an integrity builtin establishes, by the name the call site
    /// resolves to. `Object.freeze` / `Object.seal` /
    /// `Object.preventExtensions` (with or without the `Object.` prefix, as
    /// `Reflect.` has no seal/freeze) and nothing else: an unrelated call
    /// establishes no state, which is the fail-closed answer.
    ///
    /// This is the single place the three built names are mapped to bits; the
    /// bit patterns mirror the runtime's own implementation so the fact side
    /// and the VM cannot disagree about what `freeze` means.
    pub fn for_builtin(name: &str) -> Option<Self> {
        match name.strip_prefix("Object.").unwrap_or(name) {
            "freeze" => Some(Self::FROZEN),
            "seal" => Some(Self::SEALED),
            "preventExtensions" => Some(Self::NON_EXTENSIBLE),
            _ => None,
        }
    }

    /// The canonical byte this state contributes to a content hash. Only
    /// non-default states are ever mixed in (see [`ShapeIntegrity::EXTENSIBLE`]),
    /// so the encoding only has to be unambiguous among the three restricted
    /// states.
    pub fn hash_byte(self) -> Option<u8> {
        match self {
            Self::NON_EXTENSIBLE => Some(1),
            Self::SEALED => Some(2),
            Self::FROZEN => Some(3),
            // The extensible state extends no digest.
            _ => None,
        }
    }
}

/// The fact grammar: one variant per proof family (FINAL.md §6.1).
///
/// Variants are grouped as:
/// * value-type proofs: `NonNull`, `ValueType`, `ExactInteger`, `IntRange`, `InBounds`
/// * object/shape proofs: `ShapeFact`, `OwnDataProperty`, `PrototypeFact`, `StableBacking`
/// * alias/escape proofs: `NoAlias`, `NoEscape`, `NoCapture`, `IdentityPreserved`
/// * instruction proofs: `MemoryDependenceFree`, `FPReassoc`
/// * call proof: `CallTarget`
/// * machine-level proofs: `Aligned`
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Fact {
    /// `value` is neither `null` nor `undefined`.
    NonNull(ValueId),
    /// `value` has exactly type `ty` (e.g. `Type::ArrayObject(ElemKind::PackedDouble)`).
    ValueType(ValueId, Type),
    /// `value` is an exact integer (ToInt32/ToUint32 semantics apply verbatim).
    ExactInteger(ValueId),
    /// `value` ∈ [lo, hi], inclusive.
    IntRange(ValueId, i64, i64),
    /// `value` is an ordinary object with exactly shape `shape` (monomorphic).
    ShapeFact(ValueId, ShapeId),
    /// `value` has an own data property `key` with a known stable descriptor.
    OwnDataProperty(ValueId, PropertyKey),
    /// `value`'s prototype chain is exactly `chain` (ordered shape IDs, root last).
    PrototypeFact(ValueId, Vec<ShapeId>),
    /// `value` ∈ [lo, hi) as an array/typed-array index — provably in bounds.
    InBounds(ValueId, u64, u64),
    /// `value`'s backing store cannot detach/resize/free between def and use.
    StableBacking(ValueId),
    /// `a` and `b` do not alias (no common abstract location).
    NoAlias(ValueId, ValueId),
    /// `value` does not escape the current function (no return/store/capture edge).
    NoEscape(ValueId),
    /// `value` is not captured by any closure created in the region.
    NoCapture(ValueId),
    /// `value`'s identity (`===`) is preserved across the region.
    IdentityPreserved(ValueId),
    /// Instruction `inst` has no memory dependence (pure w.r.t. MemorySSA).
    MemoryDependenceFree(InstId),
    /// Calls through `value` always target function `func` (devirtualization).
    CallTarget(ValueId, FuncId),
    /// `value`'s address is aligned to `align` bytes (power of two).
    Aligned(ValueId, u32),
    /// Instruction `inst` may be FP-reassociated under strict FP semantics (C5).
    FPReassoc(InstId),
}

impl Fact {
    /// The primary value subject of this fact (`None` for instruction-only facts).
    pub fn subject_value(&self) -> Option<ValueId> {
        match self {
            Fact::NonNull(v)
            | Fact::ValueType(v, _)
            | Fact::ExactInteger(v)
            | Fact::IntRange(v, ..)
            | Fact::ShapeFact(v, _)
            | Fact::OwnDataProperty(v, _)
            | Fact::PrototypeFact(v, _)
            | Fact::InBounds(v, ..)
            | Fact::StableBacking(v)
            | Fact::NoEscape(v)
            | Fact::NoCapture(v)
            | Fact::IdentityPreserved(v)
            | Fact::CallTarget(v, _)
            | Fact::Aligned(v, _) => Some(*v),
            Fact::NoAlias(a, _) => Some(*a),
            Fact::MemoryDependenceFree(_) | Fact::FPReassoc(_) => None,
        }
    }

    /// All value subjects (`NoAlias` has two; instruction-only facts have none).
    pub fn subject_values(&self) -> Vec<ValueId> {
        match self {
            Fact::NoAlias(a, b) => vec![*a, *b],
            Fact::MemoryDependenceFree(_) | Fact::FPReassoc(_) => Vec::new(),
            f => match f.subject_value() {
                Some(v) => vec![v],
                None => Vec::new(),
            },
        }
    }

    /// The instruction subject (`MemoryDependenceFree` / `FPReassoc` only).
    pub fn subject_inst(&self) -> Option<InstId> {
        match self {
            Fact::MemoryDependenceFree(i) | Fact::FPReassoc(i) => Some(*i),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all_variants() -> Vec<Fact> {
        vec![
            Fact::NonNull(ValueId(1)),
            Fact::ValueType(ValueId(2), Type::ArrayObject(crate::ir::types::ElemKind::PackedDouble)),
            Fact::ExactInteger(ValueId(3)),
            Fact::IntRange(ValueId(4), 0, 100),
            Fact::ShapeFact(ValueId(5), ShapeId(7)),
            Fact::OwnDataProperty(ValueId(6), PropertyKey::Static(0)),
            Fact::PrototypeFact(ValueId(8), vec![ShapeId(1), ShapeId(2)]),
            Fact::InBounds(ValueId(9), 0, 64),
            Fact::StableBacking(ValueId(10)),
            Fact::NoAlias(ValueId(11), ValueId(12)),
            Fact::NoEscape(ValueId(13)),
            Fact::NoCapture(ValueId(14)),
            Fact::IdentityPreserved(ValueId(15)),
            Fact::MemoryDependenceFree(InstId(16)),
            Fact::CallTarget(ValueId(17), FuncId(3)),
            Fact::Aligned(ValueId(18), 8),
            Fact::FPReassoc(InstId(19)),
        ]
    }

    #[test]
    fn test_fact_grammar() {
        // Every variant serializes and deserializes losslessly through bincode
        // (the proof-package / artifact path, C3).
        for f in all_variants() {
            let bytes = bincode::serialize(&f).expect("serialize fact");
            let back: Fact = bincode::deserialize(&bytes).expect("deserialize fact");
            assert_eq!(&back, &f, "bincode round-trip failed for {:?}", f);
        }
        // FactId round-trips too.
        let id = FactId(42);
        let bytes = bincode::serialize(&id).expect("serialize fact id");
        let back: FactId = bincode::deserialize(&bytes).expect("deserialize fact id");
        assert_eq!(back, id);
        // Subject accessors.
        assert_eq!(Fact::ExactInteger(ValueId(3)).subject_value(), Some(ValueId(3)));
        assert_eq!(
            Fact::NoAlias(ValueId(11), ValueId(12)).subject_values(),
            vec![ValueId(11), ValueId(12)]
        );
        assert_eq!(Fact::MemoryDependenceFree(InstId(16)).subject_inst(), Some(InstId(16)));
        assert_eq!(Fact::MemoryDependenceFree(InstId(16)).subject_value(), None);
        assert_eq!(Fact::FPReassoc(InstId(19)).subject_inst(), Some(InstId(19)));
        assert!(Fact::StableBacking(ValueId(10)).subject_inst().is_none());
        // All 17 grammar variants are covered.
        assert_eq!(all_variants().len(), 17);
    }

    #[test]
    fn test_shape_integrity_ladder_and_builtin_mapping() {
        // The three builtins are one monotone ladder, and the mapping is the
        // single place the names become bits (mirroring the runtime's own
        // `vm_object_integrity`).
        assert_eq!(ShapeIntegrity::for_builtin("freeze"), Some(ShapeIntegrity::FROZEN));
        assert_eq!(ShapeIntegrity::for_builtin("Object.freeze"), Some(ShapeIntegrity::FROZEN));
        assert_eq!(ShapeIntegrity::for_builtin("seal"), Some(ShapeIntegrity::SEALED));
        assert_eq!(ShapeIntegrity::for_builtin("Object.seal"), Some(ShapeIntegrity::SEALED));
        assert_eq!(
            ShapeIntegrity::for_builtin("preventExtensions"),
            Some(ShapeIntegrity::NON_EXTENSIBLE)
        );
        assert_eq!(
            ShapeIntegrity::for_builtin("Object.preventExtensions"),
            Some(ShapeIntegrity::NON_EXTENSIBLE)
        );
        // Nothing else establishes a state — fail closed.
        assert_eq!(ShapeIntegrity::for_builtin("defineProperty"), None);
        assert_eq!(ShapeIntegrity::for_builtin("assign"), None);
        assert_eq!(ShapeIntegrity::for_builtin(""), None);

        // The ladder: freeze implies sealed implies non-extensible.
        assert!(ShapeIntegrity::FROZEN.is_frozen());
        assert!(ShapeIntegrity::FROZEN.is_sealed());
        assert!(!ShapeIntegrity::FROZEN.is_extensible());
        assert!(ShapeIntegrity::SEALED.is_sealed());
        assert!(!ShapeIntegrity::SEALED.is_frozen());
        assert!(!ShapeIntegrity::NON_EXTENSIBLE.is_extensible());
        assert!(!ShapeIntegrity::NON_EXTENSIBLE.is_sealed());
        assert!(ShapeIntegrity::default().is_extensible());
        assert!(!ShapeIntegrity::default().is_sealed());
        assert!(!ShapeIntegrity::default().is_frozen());

        // The store-gate predicate: only the frozen state refuses a store.
        assert!(!ShapeIntegrity::FROZEN.allows_own_store());
        assert!(ShapeIntegrity::SEALED.allows_own_store());
        assert!(ShapeIntegrity::NON_EXTENSIBLE.allows_own_store());
        assert!(ShapeIntegrity::EXTENSIBLE.allows_own_store());
        // Only the non-extensible states refuse a new property.
        assert!(!ShapeIntegrity::FROZEN.allows_own_add());
        assert!(!ShapeIntegrity::SEALED.allows_own_add());
        assert!(!ShapeIntegrity::NON_EXTENSIBLE.allows_own_add());
        assert!(ShapeIntegrity::EXTENSIBLE.allows_own_add());

        // Monotone composition: the more restrictive state wins, and a weaker
        // state never clears a stronger one (there is no `Object.unfreeze`).
        assert_eq!(
            ShapeIntegrity::FROZEN.most_restrictive(ShapeIntegrity::EXTENSIBLE),
            ShapeIntegrity::FROZEN
        );
        assert_eq!(
            ShapeIntegrity::EXTENSIBLE.most_restrictive(ShapeIntegrity::FROZEN),
            ShapeIntegrity::FROZEN
        );
        assert_eq!(
            ShapeIntegrity::SEALED.most_restrictive(ShapeIntegrity::NON_EXTENSIBLE),
            ShapeIntegrity::SEALED
        );
        assert_eq!(
            ShapeIntegrity::EXTENSIBLE.most_restrictive(ShapeIntegrity::EXTENSIBLE),
            ShapeIntegrity::EXTENSIBLE
        );

        // Only the three restricted states extend a digest; the ordinary
        // extensible state extends nothing, so an extensible shape keeps
        // exactly the digest its content always had.
        assert_eq!(ShapeIntegrity::EXTENSIBLE.hash_byte(), None);
        assert_eq!(ShapeIntegrity::default().hash_byte(), None);
        let bytes: Vec<u8> = [
            ShapeIntegrity::NON_EXTENSIBLE,
            ShapeIntegrity::SEALED,
            ShapeIntegrity::FROZEN,
        ]
        .iter()
        .map(|s| s.hash_byte().expect("a restricted state extends a digest"))
        .collect();
        assert_eq!(bytes, vec![1, 2, 3], "the three states hash distinctly");

        // And the states round-trip through bincode with the facts they ride
        // beside (C3).
        for s in [
            ShapeIntegrity::EXTENSIBLE,
            ShapeIntegrity::NON_EXTENSIBLE,
            ShapeIntegrity::SEALED,
            ShapeIntegrity::FROZEN,
        ] {
            let bytes = bincode::serialize(&s).expect("serialize integrity");
            let back: ShapeIntegrity = bincode::deserialize(&bytes).expect("deserialize integrity");
            assert_eq!(back, s);
        }
    }
}
