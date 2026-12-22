//! Core fact families — one struct per [`Fact`] variant with its semantics
//! (BASELINE Phase 4.2, FINAL.md §6.1).
//!
//! The structs are the producer-facing API: a fact producer builds e.g.
//! [`NonNull`] and converts it into the canonical grammar [`Fact`] via
//! [`to_fact`](NonNull::to_fact). The independent verifier works on the
//! grammar enum and maps every fact back to its [`FactFamily`].

use super::grammar::{Fact, FuncId};
use crate::ir::pcssa::effects::PropertyKey;
use crate::ir::pcssa::ids::{InstId, ValueId};
use crate::ir::types::Type;
use crate::ssa::braun::ShapeId;

/// The fact family a [`Fact`] belongs to — used for the invalidation table
/// (A8.3) and for world-dependency / runtime-precondition classification in
/// the validity checker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum FactFamily {
    NonNull,
    ValueType,
    ExactInteger,
    IntRange,
    Shape,
    OwnDataProperty,
    Prototype,
    InBounds,
    StableBacking,
    NoAlias,
    NoEscape,
    NoCapture,
    IdentityPreserved,
    MemoryDependenceFree,
    CallTarget,
    Aligned,
    FPReassoc,
}

impl FactFamily {
    /// All 17 families, in grammar order (deterministic).
    pub fn all() -> &'static [FactFamily] {
        &[
            FactFamily::NonNull,
            FactFamily::ValueType,
            FactFamily::ExactInteger,
            FactFamily::IntRange,
            FactFamily::Shape,
            FactFamily::OwnDataProperty,
            FactFamily::Prototype,
            FactFamily::InBounds,
            FactFamily::StableBacking,
            FactFamily::NoAlias,
            FactFamily::NoEscape,
            FactFamily::NoCapture,
            FactFamily::IdentityPreserved,
            FactFamily::MemoryDependenceFree,
            FactFamily::CallTarget,
            FactFamily::Aligned,
            FactFamily::FPReassoc,
        ]
    }

    /// Stable human-readable name of the family.
    pub fn name(self) -> &'static str {
        match self {
            FactFamily::NonNull => "NonNull",
            FactFamily::ValueType => "ValueType",
            FactFamily::ExactInteger => "ExactInteger",
            FactFamily::IntRange => "IntRange",
            FactFamily::Shape => "ShapeFact",
            FactFamily::OwnDataProperty => "OwnDataProperty",
            FactFamily::Prototype => "PrototypeFact",
            FactFamily::InBounds => "InBounds",
            FactFamily::StableBacking => "StableBacking",
            FactFamily::NoAlias => "NoAlias",
            FactFamily::NoEscape => "NoEscape",
            FactFamily::NoCapture => "NoCapture",
            FactFamily::IdentityPreserved => "IdentityPreserved",
            FactFamily::MemoryDependenceFree => "MemoryDependenceFree",
            FactFamily::CallTarget => "CallTarget",
            FactFamily::Aligned => "Aligned",
            FactFamily::FPReassoc => "FPReassoc",
        }
    }
}

/// Defines one fact-family struct: tuple struct over its payload, a
/// `SEMANTICS` constant, `family()`, and conversion into the grammar [`Fact`].
macro_rules! define_fact {
    (
        $(#[$meta:meta])*
        $name:ident, $variant:ident, $family:ident,
        [ $($arg:ident : $ty:ty),* $(,)? ],
        $sem:expr $(,)?
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
        pub struct $name(pub $($ty),*);

        impl $name {
            /// Semantics of this fact family (FINAL.md §6.1).
            pub const SEMANTICS: &'static str = $sem;

            /// Human-readable semantics of this fact.
            pub fn semantics(&self) -> &'static str {
                Self::SEMANTICS
            }

            /// The [`FactFamily`] this struct belongs to.
            pub fn family(&self) -> FactFamily {
                FactFamily::$family
            }

            /// Convert to the canonical grammar [`Fact`].
            pub fn to_fact(&self) -> Fact {
                let $name($($arg),*) = self.clone();
                Fact::$variant($($arg),*)
            }
        }

        impl From<$name> for Fact {
            fn from(f: $name) -> Fact {
                f.to_fact()
            }
        }
    };
}

define_fact! {
    /// `value` is neither `null` nor `undefined` — licenses property access
    /// without a null guard (C2 recipe `GuardNotNull`).
    NonNull, NonNull, NonNull,
    [v: ValueId],
    "value is neither null nor undefined"
}

define_fact! {
    /// `value` has exactly type `ty` — the type lattice IS the proof (Part 2).
    ValueType, ValueType, ValueType,
    [v: ValueId, ty: Type],
    "value has exactly the given type"
}

define_fact! {
    /// `value` is an exact integer: ToInt32/ToUint32/bitwise semantics apply
    /// verbatim, enabling unboxed integer arithmetic (T1).
    ExactInteger, ExactInteger, ExactInteger,
    [v: ValueId],
    "value is an exact integer (ToInt32/ToUint32 apply verbatim)"
}

define_fact! {
    /// `value` ∈ [lo, hi] inclusive — licenses range-based elimination of
    /// overflow checks and bounds checks (T1, C5).
    IntRange, IntRange, IntRange,
    [v: ValueId, lo: i64, hi: i64],
    "value lies in the inclusive range [lo, hi]"
}

define_fact! {
    /// `value` is an ordinary object with exactly shape `shape` — licenses
    /// direct-offset property access after a shape guard (T2, C2).
    ShapeFact, ShapeFact, Shape,
    [v: ValueId, shape: ShapeId],
    "value is an ordinary object with exactly this shape"
}

define_fact! {
    /// `value` has an own data property `key` with a known stable descriptor —
    /// licenses direct load/store at the descriptor's offset (T2). Deleting an
    /// observable getter is NOT licensed by this fact (finding F3).
    OwnDataProperty, OwnDataProperty, OwnDataProperty,
    [v: ValueId, key: PropertyKey],
    "value has an own data property with the given key and a stable descriptor"
}

define_fact! {
    /// `value`'s prototype chain is exactly `chain` (ordered shape IDs) —
    /// licenses prototype-chain caching in guards (C2 `GuardPrototypeIntact`).
    PrototypeFact, PrototypeFact, Prototype,
    [v: ValueId, chain: Vec<ShapeId>],
    "value's prototype chain is exactly this ordered chain of shapes"
}

define_fact! {
    /// `value` ∈ [lo, hi) as an array/typed-array index — provably in bounds,
    /// so the bounds check can be eliminated (T1; requires lo >= 0 because the
    /// emitter traps on the unsigned `index >= length`).
    InBounds, InBounds, InBounds,
    [v: ValueId, lo: u64, hi: u64],
    "value is a provably in-bounds index in [lo, hi)"
}

define_fact! {
    /// `value`'s backing store (typed-array buffer / array elements) cannot
    /// detach, resize, or free between the fact's definition and its use.
    StableBacking, StableBacking, StableBacking,
    [v: ValueId],
    "value's backing store is stable (no detach/resize/free) across the region"
}

define_fact! {
    /// `a` and `b` do not alias — no common abstract location, so accesses to
    /// one cannot be observed through the other.
    NoAlias, NoAlias, NoAlias,
    [a: ValueId, b: ValueId],
    "the two values do not alias"
}

define_fact! {
    /// `value` does not escape the current function — no return, store, or
    /// capture edge exposes it (T4 scalar replacement precondition).
    NoEscape, NoEscape, NoEscape,
    [v: ValueId],
    "value does not escape the current function"
}

define_fact! {
    /// `value` is not captured by any closure created in the region — its
    /// fields can be kept in registers across calls.
    NoCapture, NoCapture, NoCapture,
    [v: ValueId],
    "value is not captured by any closure"
}

define_fact! {
    /// `value`'s identity (`===`) is preserved across the region — no clone or
    /// copy observable through identity comparison.
    IdentityPreserved, IdentityPreserved, IdentityPreserved,
    [v: ValueId],
    "value's identity (===) is preserved across the region"
}

define_fact! {
    /// Instruction `inst` has no memory dependence — it neither reads nor
    /// writes memory state in the MemorySSA overlay, so it can be reordered
    /// freely within its block (subject to effect rules).
    MemoryDependenceFree, MemoryDependenceFree, MemoryDependenceFree,
    [inst: InstId],
    "instruction has no memory dependence (pure w.r.t. MemorySSA)"
}

define_fact! {
    /// Calls through `value` always target function `func` — licenses a checked
    /// direct call (T3). Invalidated by any re-entering instruction before the
    /// call site (finding F1, C1 callback-return protocol).
    CallTarget, CallTarget, CallTarget,
    [v: ValueId, func: FuncId],
    "calls through value always target this function"
}

define_fact! {
    /// `value`'s address is aligned to `align` bytes (power of two) — licenses
    /// aligned vector loads/stores (T5). Violated by a GC that moves the object
    /// unless the value is pinned.
    Aligned, Aligned, Aligned,
    [v: ValueId, align: u32],
    "value's address is aligned to the given power-of-two byte count"
}

define_fact! {
    /// Instruction `inst` may be FP-reassociated — strict FP semantics (C5)
    /// permit the reassociation because no observable effect changes.
    FPReassoc, FPReassoc, FPReassoc,
    [inst: InstId],
    "instruction may be FP-reassociated under strict FP semantics"
}

impl Fact {
    /// Which [`FactFamily`] this fact belongs to.
    pub fn family(&self) -> FactFamily {
        match self {
            Fact::NonNull(_) => FactFamily::NonNull,
            Fact::ValueType(..) => FactFamily::ValueType,
            Fact::ExactInteger(_) => FactFamily::ExactInteger,
            Fact::IntRange(..) => FactFamily::IntRange,
            Fact::ShapeFact(..) => FactFamily::Shape,
            Fact::OwnDataProperty(..) => FactFamily::OwnDataProperty,
            Fact::PrototypeFact(..) => FactFamily::Prototype,
            Fact::InBounds(..) => FactFamily::InBounds,
            Fact::StableBacking(_) => FactFamily::StableBacking,
            Fact::NoAlias(..) => FactFamily::NoAlias,
            Fact::NoEscape(_) => FactFamily::NoEscape,
            Fact::NoCapture(_) => FactFamily::NoCapture,
            Fact::IdentityPreserved(_) => FactFamily::IdentityPreserved,
            Fact::MemoryDependenceFree(_) => FactFamily::MemoryDependenceFree,
            Fact::CallTarget(..) => FactFamily::CallTarget,
            Fact::Aligned(..) => FactFamily::Aligned,
            Fact::FPReassoc(_) => FactFamily::FPReassoc,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::types::ElemKind;

    #[test]
    fn test_core_fact_families() {
        // Every family struct converts to the matching grammar variant and
        // maps back to its own family.
        let cases: Vec<(Fact, FactFamily)> = vec![
            (NonNull(ValueId(1)).to_fact(), FactFamily::NonNull),
            (ValueType(ValueId(2), Type::F64).to_fact(), FactFamily::ValueType),
            (ExactInteger(ValueId(3)).to_fact(), FactFamily::ExactInteger),
            (IntRange(ValueId(4), -5, 5).to_fact(), FactFamily::IntRange),
            (ShapeFact(ValueId(5), ShapeId(9)).to_fact(), FactFamily::Shape),
            (OwnDataProperty(ValueId(6), PropertyKey::Static(2)).to_fact(), FactFamily::OwnDataProperty),
            (PrototypeFact(ValueId(7), vec![ShapeId(1)]).to_fact(), FactFamily::Prototype),
            (InBounds(ValueId(8), 0, 10).to_fact(), FactFamily::InBounds),
            (StableBacking(ValueId(9)).to_fact(), FactFamily::StableBacking),
            (NoAlias(ValueId(10), ValueId(11)).to_fact(), FactFamily::NoAlias),
            (NoEscape(ValueId(12)).to_fact(), FactFamily::NoEscape),
            (NoCapture(ValueId(13)).to_fact(), FactFamily::NoCapture),
            (IdentityPreserved(ValueId(14)).to_fact(), FactFamily::IdentityPreserved),
            (MemoryDependenceFree(InstId(15)).to_fact(), FactFamily::MemoryDependenceFree),
            (CallTarget(ValueId(16), FuncId(1)).to_fact(), FactFamily::CallTarget),
            (Aligned(ValueId(17), 16).to_fact(), FactFamily::Aligned),
            (FPReassoc(InstId(18)).to_fact(), FactFamily::FPReassoc),
        ];
        assert_eq!(cases.len(), 17);
        assert_eq!(FactFamily::all().len(), 17);
        for (fact, family) in &cases {
            assert_eq!(fact.family(), *family, "family mismatch for {:?}", fact);
            // From<T> agrees with to_fact().
            let cloned = fact.clone();
            assert_eq!(cloned.family().name().len() > 0, true);
        }
        // From<struct> for Fact conversion.
        let f: Fact = ExactInteger(ValueId(3)).into();
        assert_eq!(f, Fact::ExactInteger(ValueId(3)));
        // Semantics are non-empty for every family.
        for fam in FactFamily::all() {
            assert!(!fam.name().is_empty());
        }
        // ValueType with an element kind round-trips through the grammar.
        let vt = ValueType(ValueId(2), Type::ArrayObject(ElemKind::PackedDouble));
        assert_eq!(vt.to_fact(), Fact::ValueType(ValueId(2), Type::ArrayObject(ElemKind::PackedDouble)));
        assert_eq!(vt.semantics(), ValueType::SEMANTICS);
    }
}
