// JX-IR Shared Guard Recipes — BASELINE C2 (specs/guard_recipes.md)
//
// ONE vocabulary of guards + terminal actions, shared by the JX-VM bytecode
// path (`ic/vm_ic.rs`) and the JX-Metal native path (`ir/pcssa/ops.rs` →
// `backend/mssa.rs`). This module is the authoring half: a recipe is built
// here, verified here, and projected onto the PC-SSA `GuardRecipe` the
// backend lowers. There is no second definition of a property fast path.
//
// The C2 contract, made executable:
//
//   * **Enumerated guards** — `PropertyGuard`: the five property guards
//     (`ExactShape`, `OwnDataProperty`, `StableDescriptor`, `PrototypeDeps`,
//     `NoUnknownCall`) plus the cheap `NonNull` pre-check. Nothing else may
//     guard a specialized property access.
//   * **Terminal actions** — `GuardTerminal`: `DirectOffsetLoad`,
//     `DirectOffsetStore`, `HelperCall`, `TrapToVm`. A direct-offset terminal
//     is only sound behind the full five-guard set (finding F3: a valid fact
//     is not a valid rewrite — deleting an observable getter, or a prototype
//     mutation, must not be skipped by a raw slot load).
//   * **Retry rules** — a guard failure re-checks and falls back to the
//     generic helper (`HelperCall`) or traps to the VM (`TrapToVm`); it never
//     guesses. `GuardEpoch` is the re-check point for prototype dependencies.
//   * **Generic fallback** — `PropertyGuardRecipe::helper_fallback` is always
//     sound and always available.
//   * **Invalidation** — every dependency a recipe reads names an
//     `InvalidationKey` (`ir/guards.rs`) that some registered
//     `InvalidationTrigger` must cover, or the recipe is rejected.
//   * **Proof-fact mapping** — `required_facts` / `GuardAdmission` turn a
//     recipe into the fact set Metal's admission consumes, in the same
//     plain-data shape as `ir/summary/dps.rs::FactRef`.
//
// INVARIANT 5: a recipe is NOT a certificate. ` IcSite::requires_guard` is
// always true; feedback (`ic/feedback.rs`) steers policy only.

use crate::ir::facts::core::FactFamily;
use crate::ir::facts::grammar::Fact;
use crate::ir::guards::{proto_chain_hash, GuardEpoch, InvalidationKey};
use crate::ir::pcssa::effects::PropertyKey;
use crate::ir::pcssa::ids::{InstId, ValueId};
use crate::ir::pcssa::ops::{
    Guard as PcssaGuard, GuardRecipe, PropertyKey as OpsPropertyKey, TerminalAction,
};
use crate::ir::summary::dps::FactRef;
use crate::ssa::ShapeId;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fmt;

/// Version of the guard-recipe vocabulary. Bumped on any breaking change so a
/// cached artifact's recipes are never replayed by a mismatched reader (C3).
pub const GUARD_RECIPE_VERSION: u32 = 1;

/// The five property guards plus the cheap null pre-check, named.
///
/// A `Copy` name for each `PropertyGuard` variant so error reports, feedback
/// slots and the fact mapping can talk about a guard without owning one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum PropertyGuardKind {
    NonNull,
    ExactShape,
    OwnDataProperty,
    StableDescriptor,
    PrototypeDeps,
    NoUnknownCall,
}

impl PropertyGuardKind {
    /// All six, in the canonical order the verifier reports them in.
    pub fn all() -> &'static [PropertyGuardKind] {
        &[
            PropertyGuardKind::NonNull,
            PropertyGuardKind::ExactShape,
            PropertyGuardKind::OwnDataProperty,
            PropertyGuardKind::StableDescriptor,
            PropertyGuardKind::PrototypeDeps,
            PropertyGuardKind::NoUnknownCall,
        ]
    }

    /// Stable name, used in `DecisionReason::MissingFact` payloads.
    pub fn name(self) -> &'static str {
        match self {
            PropertyGuardKind::NonNull => "NonNull",
            PropertyGuardKind::ExactShape => "ExactShape",
            PropertyGuardKind::OwnDataProperty => "OwnDataProperty",
            PropertyGuardKind::StableDescriptor => "StableDescriptor",
            PropertyGuardKind::PrototypeDeps => "PrototypeDeps",
            PropertyGuardKind::NoUnknownCall => "NoUnknownCall",
        }
    }

    /// The fact family this guard's dependency belongs to.
    pub fn family(self) -> FactFamily {
        match self {
            PropertyGuardKind::NonNull => FactFamily::NonNull,
            PropertyGuardKind::ExactShape => FactFamily::Shape,
            PropertyGuardKind::OwnDataProperty => FactFamily::OwnDataProperty,
            PropertyGuardKind::StableDescriptor => FactFamily::OwnDataProperty,
            PropertyGuardKind::PrototypeDeps => FactFamily::Prototype,
            PropertyGuardKind::NoUnknownCall => FactFamily::MemoryDependenceFree,
        }
    }
}

/// One guard in the shared property-specialization vocabulary.
///
/// Each variant is a predicate on machine state with a declared failure
/// behavior: the guard fails, the recipe retries generically. No guard may
/// have a side effect, and no guard may be skipped because a site is warm.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PropertyGuard {
    /// `receiver` is neither `null` nor `undefined`. The cheapest check, so
    /// it is always first in a well-formed recipe.
    NonNull { receiver: ValueId },
    /// `receiver` is an ordinary object with exactly `shape`.
    ExactShape { receiver: ValueId, shape: ShapeId },
    /// `receiver` has an own *data* property at `key` (not an accessor, not a
    /// prototype member).
    OwnDataProperty { receiver: ValueId, key: PropertyKey },
    /// The descriptor at `key` is stable: not reconfigured between the guard
    /// and the terminal (no `defineProperty`, no `freeze`, no data↔accessor
    /// flip).
    StableDescriptor { receiver: ValueId, key: PropertyKey },
    /// `receiver`'s prototype chain is exactly `chain` (root last); the
    /// emitted code compares `chain_hash`.
    PrototypeDeps {
        receiver: ValueId,
        chain_hash: u64,
        chain: Vec<ShapeId>,
    },
    /// No unknown call runs between the guard and the terminal: nothing in the
    /// region can observe or mutate the receiver through user code.
    NoUnknownCall,
}

impl PropertyGuard {
    /// Build a `PrototypeDeps` guard from the chain itself (the hash is
    /// derived, never hand-supplied, so guard and proof payload cannot
    /// disagree).
    pub fn prototype_deps(receiver: ValueId, chain: Vec<ShapeId>) -> Self {
        PropertyGuard::PrototypeDeps {
            receiver,
            chain_hash: proto_chain_hash(&chain),
            chain,
        }
    }

    pub fn kind(&self) -> PropertyGuardKind {
        match self {
            PropertyGuard::NonNull { .. } => PropertyGuardKind::NonNull,
            PropertyGuard::ExactShape { .. } => PropertyGuardKind::ExactShape,
            PropertyGuard::OwnDataProperty { .. } => PropertyGuardKind::OwnDataProperty,
            PropertyGuard::StableDescriptor { .. } => PropertyGuardKind::StableDescriptor,
            PropertyGuard::PrototypeDeps { .. } => PropertyGuardKind::PrototypeDeps,
            PropertyGuard::NoUnknownCall => PropertyGuardKind::NoUnknownCall,
        }
    }

    /// The receiver this guard reads (`None` for `NoUnknownCall`, which is a
    /// property of the region rather than of one value).
    pub fn receiver(&self) -> Option<ValueId> {
        match self {
            PropertyGuard::NonNull { receiver }
            | PropertyGuard::ExactShape { receiver, .. }
            | PropertyGuard::OwnDataProperty { receiver, .. }
            | PropertyGuard::StableDescriptor { receiver, .. }
            | PropertyGuard::PrototypeDeps { receiver, .. } => Some(*receiver),
            PropertyGuard::NoUnknownCall => None,
        }
    }

    /// Cost tier, for the cheap-first ordering rule: a shape compare is a
    /// single load-and-compare, a prototype-chain hash compare and a
    /// descriptor check are not.
    pub fn is_cheap(&self) -> bool {
        matches!(
            self,
            PropertyGuard::NonNull { .. } | PropertyGuard::ExactShape { .. }
        )
    }

    /// The static property key this guard reads, if it reads one.
    pub fn descriptor_key(&self) -> Option<u32> {
        match self {
            PropertyGuard::OwnDataProperty { key: PropertyKey::Static(k), .. }
            | PropertyGuard::StableDescriptor { key: PropertyKey::Static(k), .. } => Some(*k),
            _ => None,
        }
    }

    /// True when this guard reads a *dynamic* key, whose descriptor cannot be
    /// named statically — such a dependency has no static invalidation key
    /// and the recipe must therefore stay on the generic helper.
    pub fn reads_dynamic_key(&self) -> bool {
        matches!(
            self,
            PropertyGuard::OwnDataProperty { key: PropertyKey::Dynamic, .. }
                | PropertyGuard::StableDescriptor { key: PropertyKey::Dynamic, .. }
        )
    }
}
/// The generic semantic helper a recipe falls back to.
///
/// These are the VM's canonical JS operations (`vm/helpers.rs`): the
/// always-correct path a guard failure retries through. Naming them here
/// keeps the fallback part of the recipe vocabulary rather than an
/// out-of-band convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HelperId {
    GetProperty,
    SetProperty,
    Call,
    GetElement,
    SetElement,
    ToPrimitive,
}

impl HelperId {
    pub fn name(self) -> &'static str {
        match self {
            HelperId::GetProperty => "js.get_property",
            HelperId::SetProperty => "js.set_property",
            HelperId::Call => "js.call",
            HelperId::GetElement => "js.get_element",
            HelperId::SetElement => "js.set_element",
            HelperId::ToPrimitive => "js.to_primitive",
        }
    }
}

/// What a recipe does once every guard has passed.
///
/// `DirectOffsetLoad`/`DirectOffsetStore` are the specialized terminals and
/// are only sound behind the full five-guard set. `HelperCall` and `TrapToVm`
/// are the two fallback terminals and are sound behind any guard set
/// (including none) — that is what makes the generic path the correctness
/// floor.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GuardTerminal {
    /// `*(base + offset)` — direct slot load.
    DirectOffsetLoad { base: ValueId, offset: usize },
    /// `*(base + offset) = value` — direct slot store.
    DirectOffsetStore {
        base: ValueId,
        offset: usize,
        value: ValueId,
    },
    /// Call the named generic semantic helper.
    HelperCall { helper: HelperId },
    /// Trap to the VM's generic path at `continuation` (the deopt
    /// continuation id the backend links the trap to).
    TrapToVm { continuation: u64 },
}

impl GuardTerminal {
    /// True when this terminal reads or writes a raw object slot, i.e. when
    /// it is only sound behind the full guard set.
    pub fn is_direct_offset(&self) -> bool {
        matches!(
            self,
            GuardTerminal::DirectOffsetLoad { .. } | GuardTerminal::DirectOffsetStore { .. }
        )
    }

    /// The base value the terminal operates on (`None` for the fallbacks).
    pub fn base(&self) -> Option<ValueId> {
        match self {
            GuardTerminal::DirectOffsetLoad { base, .. }
            | GuardTerminal::DirectOffsetStore { base, .. } => Some(*base),
            GuardTerminal::HelperCall { .. } | GuardTerminal::TrapToVm { .. } => None,
        }
    }

    /// Stable name for diagnostics and plan reasons.
    pub fn name(&self) -> String {
        match self {
            GuardTerminal::DirectOffsetLoad { offset, .. } => format!("direct-load@{}", offset),
            GuardTerminal::DirectOffsetStore { offset, .. } => format!("direct-store@{}", offset),
            GuardTerminal::HelperCall { helper } => format!("helper:{}", helper.name()),
            GuardTerminal::TrapToVm { continuation } => format!("trap-to-vm#{}", continuation),
        }
    }
}

/// Why a recipe is not well-formed. Every variant names a concrete defect;
/// none of them is "not optimized".
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecipeError {
    /// A direct-offset terminal with no guards at all.
    UnguardedTerminal,
    /// A direct-offset terminal missing one of the five required guards.
    MissingGuard(PropertyGuardKind),
    /// A cheap guard appears after an expensive one (ordering rule).
    OrderingViolation,
    /// The same guard kind appears twice for the same receiver.
    DuplicateGuard(PropertyGuardKind),
    /// A guard reads a receiver the terminal does not operate on.
    ReceiverMismatch,
    /// A `PrototypeDeps` guard with an empty chain: there is no chain to
    /// depend on, so the dependency cannot be invalidated.
    UnknownPrototypeChain,
    /// A guard reads a dynamic key, whose descriptor has no static
    /// invalidation key.
    DynamicKeyUnsupported,
}

impl fmt::Display for RecipeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RecipeError::UnguardedTerminal => {
                write!(f, "direct-offset terminal with no guards")
            }
            RecipeError::MissingGuard(k) => {
                write!(f, "direct-offset terminal missing required guard {}", k.name())
            }
            RecipeError::OrderingViolation => {
                write!(f, "cheap guard ordered after an expensive guard")
            }
            RecipeError::DuplicateGuard(k) => write!(f, "duplicate guard {}", k.name()),
            RecipeError::ReceiverMismatch => {
                write!(f, "guard receiver differs from the terminal base")
            }
            RecipeError::UnknownPrototypeChain => {
                write!(f, "PrototypeDeps guard carries an empty prototype chain")
            }
            RecipeError::DynamicKeyUnsupported => {
                write!(f, "guard reads a dynamic key with no static invalidation key")
            }
        }
    }
}

impl std::error::Error for RecipeError {}

impl RecipeError {
    /// True when this defect is about the terminal not being licensed by the
    /// guard set, as opposed to a structural defect in the guards themselves.
    ///
    /// The verifier reports the former as `UnsoundTerminal` (finding F3) and
    /// the latter as `MalformedRecipe`, so one `verify()` call yields the
    /// precise diagnosis rather than a generic failure.
    pub fn is_terminal_licensing(&self) -> bool {
        matches!(
            self,
            RecipeError::UnguardedTerminal | RecipeError::MissingGuard(_)
        )
    }
}

/// A guard recipe: an ordered guard sequence → one terminal action.
///
/// This is the C2 unit of specialization. It is built once per (site, shape)
/// pair, verified before it is cached, and projected onto the PC-SSA
/// `GuardRecipe` when Metal lowers the op.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PropertyGuardRecipe {
    pub guards: Vec<PropertyGuard>,
    pub terminal: GuardTerminal,
    /// Trap id the backend links a guard failure to (C4 continuation).
    pub deopt_continuation: u64,
}

/// The five guards a direct-offset terminal requires, in canonical order.
pub const REQUIRED_DIRECT_GUARDS: &[PropertyGuardKind] = &[
    PropertyGuardKind::NonNull,
    PropertyGuardKind::ExactShape,
    PropertyGuardKind::OwnDataProperty,
    PropertyGuardKind::StableDescriptor,
    PropertyGuardKind::PrototypeDeps,
    PropertyGuardKind::NoUnknownCall,
];

impl PropertyGuardRecipe {
    /// The canonical guarded property load.
    ///
    /// `NonNull → ExactShape → PrototypeDeps → OwnDataProperty →
    /// StableDescriptor → NoUnknownCall → DirectOffsetLoad`, cheap first.
    pub fn property_load(
        receiver: ValueId,
        shape: ShapeId,
        chain: Vec<ShapeId>,
        key: PropertyKey,
        offset: usize,
        deopt_continuation: u64,
    ) -> Self {
        Self {
            guards: vec![
                PropertyGuard::NonNull { receiver },
                PropertyGuard::ExactShape { receiver, shape },
                PropertyGuard::prototype_deps(receiver, chain),
                PropertyGuard::OwnDataProperty { receiver, key },
                PropertyGuard::StableDescriptor { receiver, key },
                PropertyGuard::NoUnknownCall,
            ],
            terminal: GuardTerminal::DirectOffsetLoad { base: receiver, offset },
            deopt_continuation,
        }
    }

    /// The canonical guarded property store (same guard set as the load).
    pub fn property_store(
        receiver: ValueId,
        shape: ShapeId,
        chain: Vec<ShapeId>,
        key: PropertyKey,
        offset: usize,
        value: ValueId,
        deopt_continuation: u64,
    ) -> Self {
        Self {
            guards: vec![
                PropertyGuard::NonNull { receiver },
                PropertyGuard::ExactShape { receiver, shape },
                PropertyGuard::prototype_deps(receiver, chain),
                PropertyGuard::OwnDataProperty { receiver, key },
                PropertyGuard::StableDescriptor { receiver, key },
                PropertyGuard::NoUnknownCall,
            ],
            terminal: GuardTerminal::DirectOffsetStore {
                base: receiver,
                offset,
                value,
            },
            deopt_continuation,
        }
    }

    /// The generic fallback: no guards, the semantic helper. Always sound.
    pub fn helper_fallback(helper: HelperId, deopt_continuation: u64) -> Self {
        Self {
            guards: Vec::new(),
            terminal: GuardTerminal::HelperCall { helper },
            deopt_continuation,
        }
    }

    /// The trap fallback: guards may be present, the terminal hands control
    /// back to the VM. Always sound.
    pub fn trap_fallback(deopt_continuation: u64) -> Self {
        Self {
            guards: Vec::new(),
            terminal: GuardTerminal::TrapToVm {
                continuation: deopt_continuation,
            },
            deopt_continuation,
        }
    }

    /// The guards of kind `k`, in recipe order.
    pub fn guards_of(&self, kind: PropertyGuardKind) -> Vec<&PropertyGuard> {
        self.guards.iter().filter(|g| g.kind() == kind).collect()
    }

    pub fn has_guard(&self, kind: PropertyGuardKind) -> bool {
        self.guards.iter().any(|g| g.kind() == kind)
    }

    /// The receiver the terminal operates on.
    pub fn base(&self) -> Option<ValueId> {
        self.terminal.base()
    }

    /// The required guards a direct-offset terminal is missing, in canonical
    /// order. Empty when the terminal is a fallback or fully guarded.
    pub fn missing_guards(&self) -> Vec<PropertyGuardKind> {
        if !self.terminal.is_direct_offset() {
            return Vec::new();
        }
        REQUIRED_DIRECT_GUARDS
            .iter()
            .copied()
            .filter(|k| !self.has_guard(*k))
            .collect()
    }

    /// True when the terminal is sound behind this recipe's guard set.
    ///
    /// The fallback terminals are sound behind anything; a direct-offset
    /// terminal is sound only behind all five property guards. This is the
    /// executable form of finding F3: the *fact* that a shape matches does
    /// not license a raw slot load — the getter on the prototype, the
    /// reconfigured descriptor and the unknown call all have to be ruled out
    /// by guards that are actually emitted.
    pub fn terminal_is_sound(&self) -> bool {
        if !self.terminal.is_direct_offset() {
            return true;
        }
        self.missing_guards().is_empty()
    }

    /// Structural verification: ordering, no duplicates, receiver agreement,
    /// and terminal soundness.
    pub fn verify(&self) -> Result<(), RecipeError> {
        // Ordering: cheap guards before expensive ones.
        let mut seen_expensive = false;
        for g in &self.guards {
            if !g.is_cheap() {
                seen_expensive = true;
            } else if seen_expensive {
                return Err(RecipeError::OrderingViolation);
            }
        }
        // No duplicate kind for the same receiver.
        for (i, g) in self.guards.iter().enumerate() {
            for later in &self.guards[i + 1..] {
                if g.kind() == later.kind() && g.receiver() == later.receiver() {
                    return Err(RecipeError::DuplicateGuard(g.kind()));
                }
            }
        }
        // Every guard that names a receiver must name the terminal's base:
        // a guard on some other value says nothing about the slot being
        // read or written.
        if let Some(base) = self.base() {
            for g in &self.guards {
                if let Some(r) = g.receiver() {
                    if r != base {
                        return Err(RecipeError::ReceiverMismatch);
                    }
                }
            }
        }
        // A prototype dependency with no chain cannot be invalidated.
        for g in &self.guards {
            if let PropertyGuard::PrototypeDeps { chain, .. } = g {
                if chain.is_empty() {
                    return Err(RecipeError::UnknownPrototypeChain);
                }
            }
        }
        // A dynamic key has no static invalidation key, so a specialized
        // terminal over one could never be retracted.
        if self.terminal.is_direct_offset() {
            if self.guards.iter().any(|g| g.reads_dynamic_key()) {
                return Err(RecipeError::DynamicKeyUnsupported);
            }
            if self.guards.is_empty() {
                return Err(RecipeError::UnguardedTerminal);
            }
            if let Some(k) = self.missing_guards().first() {
                return Err(RecipeError::MissingGuard(*k));
            }
        }
        Ok(())
    }

    /// The invalidation keys this recipe's dependencies name.
    ///
    /// The receiver's shape comes from the `ExactShape` guard, so a
    /// descriptor dependency is keyed by the shape it was proven on rather
    /// than by a placeholder.
    pub fn invalidation_keys(&self) -> Vec<InvalidationKey> {
        let mut keys: Vec<InvalidationKey> = Vec::new();
        let shape = self
            .guards_of(PropertyGuardKind::ExactShape)
            .first()
            .and_then(|g| match g {
                PropertyGuard::ExactShape { shape, .. } => Some(*shape),
                _ => None,
            });
        for g in &self.guards {
            match g.kind() {
                PropertyGuardKind::NonNull => {}
                PropertyGuardKind::ExactShape => {
                    if let Some(s) = shape {
                        keys.push(InvalidationKey::Shape(s));
                    }
                }
                PropertyGuardKind::OwnDataProperty | PropertyGuardKind::StableDescriptor => {
                    if let (Some(s), Some(k)) = (shape, g.descriptor_key()) {
                        keys.push(InvalidationKey::Descriptor { shape: s, key: k });
                    }
                }
                PropertyGuardKind::PrototypeDeps => {
                    if let PropertyGuard::PrototypeDeps { chain, .. } = g {
                        for s in chain {
                            keys.push(InvalidationKey::PrototypeChain(*s));
                        }
                    }
                }
                PropertyGuardKind::NoUnknownCall => keys.push(InvalidationKey::NoUnknownCall),
            }
        }
        keys
    }
}

// ---------------------------------------------------------------------------
// Guard → proof-fact mapping (what Metal's admission consumes)
// ---------------------------------------------------------------------------

/// The proof fact a guard dependency corresponds to.
///
/// This is the C2 sibling of `ir/summary/dps.rs::FactRef`: the same
/// plain-data, serde-serializable shape (value ids as `u32`, interned kind
/// payloads) so a plan can carry it, and the same discipline — an
/// unrepresentable fact is reported, never guessed.
///
/// The mapping is deliberately two-way:
///
/// * `to_grammar_fact` / `from_grammar_fact` project onto the canonical
///   proof grammar (`ir/facts/grammar.rs`), which is what the validity
///   checker replays. `StableDescriptor` projects onto the grammar's
///   `OwnDataProperty`, whose semantics ("own data property with a stable
///   descriptor") is exactly the conjunction of the two guards; the guard
///   vocabulary is finer-grained than the grammar, and the finer set is what
///   admission requires.
/// * `to_fact_ref` / `from_fact_ref` project onto the DPS plan's `FactRef`
///   for the families it already carries. `None` means "this plan format
///   cannot name that fact", which the caller reports as a missing fact
///   rather than approximating.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GuardFact {
    /// The receiver is neither `null` nor `undefined`.
    NonNull(u32),
    /// The receiver is an ordinary object with exactly this shape.
    ExactShape(u32, u32),
    /// The receiver has an own data property at `key`.
    OwnDataProperty(u32, PropertyKey),
    /// The descriptor at `key` is stable.
    StableDescriptor(u32, PropertyKey),
    /// The receiver's prototype chain is exactly `chain` (hash `chain_hash`).
    PrototypeDeps {
        value: u32,
        chain_hash: u64,
        chain: Vec<u32>,
    },
    /// No unknown call runs in the specialized region.
    NoUnknownCall,
    /// The receiver's backing store cannot detach/resize/free.
    StableBacking(u32),
}

impl GuardFact {
    /// The guard kind whose dependency this fact is.
    ///
    /// `None` for `StableBacking`, which is a typed-array (T1) dependency
    /// rather than a property guard: it rides along in the same fact set
    /// because an element fast path needs it, but it is not one of the six
    /// property guards and must never be counted as one.
    pub fn kind(&self) -> Option<PropertyGuardKind> {
        match self {
            GuardFact::NonNull(_) => Some(PropertyGuardKind::NonNull),
            GuardFact::ExactShape(..) => Some(PropertyGuardKind::ExactShape),
            GuardFact::OwnDataProperty(..) => Some(PropertyGuardKind::OwnDataProperty),
            GuardFact::StableDescriptor(..) => Some(PropertyGuardKind::StableDescriptor),
            GuardFact::PrototypeDeps { .. } => Some(PropertyGuardKind::PrototypeDeps),
            GuardFact::NoUnknownCall => Some(PropertyGuardKind::NoUnknownCall),
            GuardFact::StableBacking(_) => None,
        }
    }

    pub fn family(&self) -> FactFamily {
        match self {
            GuardFact::NonNull(_) => FactFamily::NonNull,
            GuardFact::ExactShape(..) => FactFamily::Shape,
            GuardFact::OwnDataProperty(..) | GuardFact::StableDescriptor(..) => {
                FactFamily::OwnDataProperty
            }
            GuardFact::PrototypeDeps { .. } => FactFamily::Prototype,
            GuardFact::NoUnknownCall => FactFamily::MemoryDependenceFree,
            GuardFact::StableBacking(_) => FactFamily::StableBacking,
        }
    }

    /// The value this fact is about (`None` for `NoUnknownCall`).
    pub fn subject(&self) -> Option<u32> {
        match self {
            GuardFact::NonNull(v)
            | GuardFact::ExactShape(v, _)
            | GuardFact::OwnDataProperty(v, _)
            | GuardFact::StableDescriptor(v, _)
            | GuardFact::StableBacking(v) => Some(*v),
            GuardFact::PrototypeDeps { value, .. } => Some(*value),
            GuardFact::NoUnknownCall => None,
        }
    }

    /// Stable, human-readable name — the payload of a
    /// `DecisionReason::MissingFact`.
    pub fn name(&self) -> String {
        match self {
            GuardFact::NonNull(v) => format!("NonNull(v{})", v),
            GuardFact::ExactShape(v, s) => format!("ExactShape(v{}, shape {})", v, s),
            GuardFact::OwnDataProperty(v, k) => format!("OwnDataProperty(v{}, {})", v, key_name(k)),
            GuardFact::StableDescriptor(v, k) => {
                format!("StableDescriptor(v{}, {})", v, key_name(k))
            }
            GuardFact::PrototypeDeps { value, chain_hash, .. } => {
                format!("PrototypeDeps(v{}, chain {:016x})", value, chain_hash)
            }
            GuardFact::NoUnknownCall => "NoUnknownCall".to_string(),
            GuardFact::StableBacking(v) => format!("StableBacking(v{})", v),
        }
    }

    /// Project onto the canonical proof grammar. `None` when this fact has no
    /// grammar family (it is a region property, checked by the emitted guard
    /// rather than proven by a producer).
    pub fn to_grammar_fact(&self) -> Option<Fact> {
        let vid = |n: u32| ValueId(n);
        match self {
            GuardFact::NonNull(v) => Some(Fact::NonNull(vid(*v))),
            GuardFact::ExactShape(v, s) => {
                u16::try_from(*s).ok().map(|s| Fact::ShapeFact(vid(*v), ShapeId(s)))
            }
            GuardFact::OwnDataProperty(v, k) => Some(Fact::OwnDataProperty(vid(*v), *k)),
            GuardFact::StableDescriptor(v, k) => Some(Fact::OwnDataProperty(vid(*v), *k)),
            GuardFact::PrototypeDeps { value, chain, .. } => {
                if chain.is_empty() {
                    return None;
                }
                let mut shapes = Vec::with_capacity(chain.len());
                for s in chain {
                    shapes.push(ShapeId(u16::try_from(*s).ok()?));
                }
                Some(Fact::PrototypeFact(vid(*value), shapes))
            }
            GuardFact::NoUnknownCall => None,
            GuardFact::StableBacking(v) => Some(Fact::StableBacking(vid(*v))),
        }
    }

    /// Recover a guard fact from a grammar fact. `None` for families outside
    /// the property-guard vocabulary.
    pub fn from_grammar_fact(f: &Fact) -> Option<GuardFact> {
        match f {
            Fact::NonNull(v) => Some(GuardFact::NonNull(v.0)),
            Fact::ShapeFact(v, s) => Some(GuardFact::ExactShape(v.0, s.0 as u32)),
            Fact::OwnDataProperty(v, k) => Some(GuardFact::OwnDataProperty(v.0, *k)),
            Fact::PrototypeFact(v, chain) => Some(GuardFact::PrototypeDeps {
                value: v.0,
                chain_hash: proto_chain_hash(chain),
                chain: chain.iter().map(|s| s.0 as u32).collect(),
            }),
            Fact::StableBacking(v) => Some(GuardFact::StableBacking(v.0)),
            _ => None,
        }
    }

    /// Project onto the DPS plan's `FactRef`. `None` when the plan format
    /// cannot name this fact — reported, never approximated.
    pub fn to_fact_ref(&self) -> Option<FactRef> {
        match self {
            GuardFact::NonNull(v) => Some(FactRef::NonNull(*v)),
            GuardFact::StableBacking(v) => Some(FactRef::StableBacking(*v)),
            _ => None,
        }
    }

    /// Recover a guard fact from a plan `FactRef`.
    pub fn from_fact_ref(r: &FactRef) -> Option<GuardFact> {
        match r {
            FactRef::NonNull(v) => Some(GuardFact::NonNull(*v)),
            FactRef::StableBacking(v) => Some(GuardFact::StableBacking(*v)),
            _ => None,
        }
    }
}

/// Render a property key for diagnostics.
pub fn key_name(key: &PropertyKey) -> String {
    match key {
        PropertyKey::Static(k) => format!("#{}", k),
        PropertyKey::Dynamic => "dynamic".to_string(),
    }
}

impl PropertyGuardRecipe {
    /// The proof facts this recipe's guards depend on, in guard order.
    ///
    /// This is the set Metal's admission checks: a recipe is admissible when
    /// every fact here is in the producer's proven set AND the recipe's
    /// terminal is sound (see `terminal_is_sound`).
    pub fn required_facts(&self) -> Vec<GuardFact> {
        let mut out = Vec::with_capacity(self.guards.len());
        for g in &self.guards {
            match g {
                PropertyGuard::NonNull { receiver } => {
                    out.push(GuardFact::NonNull(receiver.0));
                }
                PropertyGuard::ExactShape { receiver, shape } => {
                    out.push(GuardFact::ExactShape(receiver.0, shape.0 as u32));
                }
                PropertyGuard::OwnDataProperty { receiver, key } => {
                    out.push(GuardFact::OwnDataProperty(receiver.0, *key));
                }
                PropertyGuard::StableDescriptor { receiver, key } => {
                    out.push(GuardFact::StableDescriptor(receiver.0, *key));
                }
                PropertyGuard::PrototypeDeps {
                    receiver,
                    chain_hash,
                    chain,
                } => {
                    out.push(GuardFact::PrototypeDeps {
                        value: receiver.0,
                        chain_hash: *chain_hash,
                        chain: chain.iter().map(|s| s.0 as u32).collect(),
                    });
                }
                PropertyGuard::NoUnknownCall => out.push(GuardFact::NoUnknownCall),
            }
        }
        out
    }

    /// The required facts this recipe is missing from `proven`, in order.
    ///
    /// Comparison happens at the *grammar* level, not the guard-vocabulary
    /// level: `StableDescriptor` and `OwnDataProperty` project onto the same
    /// `Fact::OwnDataProperty`, so a producer that proved the own-data-
    /// property fact has proven both guards' dependency. Comparing the
    /// finer-grained names directly would make the fold unsatisfiable.
    pub fn missing_facts(&self, proven: &HashSet<Fact>) -> Vec<GuardFact> {
        self.required_facts()
            .into_iter()
            .filter(|f| match f.to_grammar_fact() {
                // A region property (`NoUnknownCall`) is checked by the
                // emitted guard, not proven by a producer.
                None => false,
                Some(g) => !proven.contains(&g),
            })
            .collect()
    }

    /// Project onto the PC-SSA `GuardRecipe` the backend lowers.
    ///
    /// `None` for the fallback terminals: PC-SSA expresses "no fast path" by
    /// carrying no recipe at all, which is exactly the generic fallback the
    /// C2 contract requires — there is no helper-call terminal to invent.
    pub fn to_pcssa(&self) -> Option<GuardRecipe> {
        let terminal = match &self.terminal {
            GuardTerminal::DirectOffsetLoad { base, offset } => {
                TerminalAction::LoadOffset {
                    base: *base,
                    offset: *offset,
                }
            }
            GuardTerminal::DirectOffsetStore { base, offset, value } => TerminalAction::StoreOffset {
                base: *base,
                offset: *offset,
                value: *value,
            },
            GuardTerminal::HelperCall { .. } | GuardTerminal::TrapToVm { .. } => return None,
        };
        let mut guards: Vec<PcssaGuard> = Vec::with_capacity(self.guards.len());
        for g in &self.guards {
            match g {
                PropertyGuard::NonNull { receiver } => guards.push(PcssaGuard::GuardNotNull {
                    ptr: *receiver,
                }),
                PropertyGuard::ExactShape { receiver, shape } => {
                    guards.push(PcssaGuard::GuardShape {
                        receiver: *receiver,
                        expected_shape: *shape,
                    })
                }
                PropertyGuard::PrototypeDeps {
                    receiver,
                    chain_hash,
                    ..
                } => guards.push(PcssaGuard::GuardPrototypeIntact {
                    receiver: *receiver,
                    chain_hash: *chain_hash,
                }),
                PropertyGuard::OwnDataProperty { receiver, key }
                | PropertyGuard::StableDescriptor { receiver, key } => {
                    // The PC-SSA vocabulary has one own-property guard whose
                    // semantics ("has own property at key && descriptor
                    // writable") is the conjunction of these two, so the
                    // second one must not be emitted twice.
                    let projected = PcssaGuard::GuardOwnProperty {
                        receiver: *receiver,
                        key: to_ops_key(key),
                    };
                    if !guards.contains(&projected) {
                        guards.push(projected);
                    }
                }
                PropertyGuard::NoUnknownCall => guards.push(PcssaGuard::GuardNoReentry),
            }
        }
        Some(GuardRecipe {
            guards,
            terminal,
            deopt_continuation: self.deopt_continuation,
        })
    }

    /// Wrap this recipe in the PC-SSA property op Metal lowers.
    ///
    /// `value = None` builds a `GetProperty`; `Some(v)` builds a
    /// `SetProperty`. `None` when the recipe has no PC-SSA fast path (a
    /// fallback terminal) — the caller keeps the op generic.
    pub fn to_pc_property_op(
        &self,
        inst: InstId,
        receiver: ValueId,
        key: PropertyKey,
        value: Option<ValueId>,
    ) -> Option<crate::ir::pcssa::ops::PcPropertyOp> {
        use crate::ir::pcssa::ops::PcPropertyOp;
        let recipe = self.to_pcssa()?;
        let ops_key = to_ops_key(&key);
        Some(match value {
            None => PcPropertyOp::GetProperty {
                inst,
                receiver,
                key: ops_key,
                recipe,
            },
            Some(v) => PcPropertyOp::SetProperty {
                inst,
                receiver,
                key: ops_key,
                value: v,
                recipe,
            },
        })
    }

    /// Deterministic identity of this recipe, for feedback slots and cache
    /// keys. Folds the canonical guard order, the terminal and the
    /// continuation id; two recipes hash equal only when they are equal.
    pub fn recipe_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |bytes: &[u8], h: &mut u64| {
            for b in bytes {
                *h ^= *b as u64;
                *h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        for g in &self.guards {
            mix(&[g.kind() as u8], &mut h);
            if let Some(r) = g.receiver() {
                mix(&r.0.to_le_bytes(), &mut h);
            }
            match g {
                PropertyGuard::ExactShape { shape, .. } => mix(&shape.0.to_le_bytes(), &mut h),
                PropertyGuard::OwnDataProperty { key, .. }
                | PropertyGuard::StableDescriptor { key, .. } => match key {
                    PropertyKey::Static(k) => {
                        mix(&[1u8], &mut h);
                        mix(&k.to_le_bytes(), &mut h);
                    }
                    PropertyKey::Dynamic => mix(&[0u8], &mut h),
                },
                PropertyGuard::PrototypeDeps { chain_hash, chain, .. } => {
                    mix(&chain_hash.to_le_bytes(), &mut h);
                    mix(&(chain.len() as u64).to_le_bytes(), &mut h);
                    for s in chain {
                        mix(&s.0.to_le_bytes(), &mut h);
                    }
                }
                _ => {}
            }
        }
        mix(&[0xff], &mut h);
        match &self.terminal {
            GuardTerminal::DirectOffsetLoad { base, offset } => {
                mix(&[1u8], &mut h);
                mix(&base.0.to_le_bytes(), &mut h);
                mix(&(*offset as u64).to_le_bytes(), &mut h);
            }
            GuardTerminal::DirectOffsetStore { base, offset, value } => {
                mix(&[2u8], &mut h);
                mix(&base.0.to_le_bytes(), &mut h);
                mix(&(*offset as u64).to_le_bytes(), &mut h);
                mix(&value.0.to_le_bytes(), &mut h);
            }
            GuardTerminal::HelperCall { helper } => {
                mix(&[3u8, *helper as u8], &mut h);
            }
            GuardTerminal::TrapToVm { continuation } => {
                mix(&[4u8], &mut h);
                mix(&continuation.to_le_bytes(), &mut h);
            }
        }
        mix(&self.deopt_continuation.to_le_bytes(), &mut h);
        h
    }
}

/// Convert the canonical property key to the PC-SSA op vocabulary's key.
fn to_ops_key(key: &PropertyKey) -> OpsPropertyKey {
    match key {
        PropertyKey::Static(k) => OpsPropertyKey::Static(*k),
        PropertyKey::Dynamic => OpsPropertyKey::Dynamic,
    }
}

// ---------------------------------------------------------------------------
// Admission: the recipe + the proven fact set Metal consumes
// ---------------------------------------------------------------------------

/// The maximum number of (shape, recipe) pairs one `GuardBook` caches.
///
/// Same bound as the IC site ladder (`ic::vm_ic::POLY_MAX_ENTRIES`): a guard
/// book that outgrew its site's polymorphic bound would be caching handlers
/// the site itself refuses to cache.
pub const GUARD_BOOK_MAX_ENTRIES: usize = crate::ic::vm_ic::POLY_MAX_ENTRIES;

/// The admission decision for one recipe against one proven fact set.
///
/// This is the seam between the IC layer and Metal's DPS admission
/// (`ir/summary/dps.rs`): the IC produces the recipe, the fact producers
/// produce the proven set, and this answers "is the guarded fast path
/// admissible, and if not, exactly which fact is missing".
#[derive(Debug, Clone)]
pub struct GuardAdmission {
    pub recipe: PropertyGuardRecipe,
    /// The proven facts, in the guard vocabulary (for reporting).
    pub proven: Vec<GuardFact>,
    /// The proven facts in the canonical grammar, which is what the
    /// comparison in [`GuardAdmission::missing`] runs against.
    proven_grammar: HashSet<Fact>,
}

impl GuardAdmission {
    /// Build the admission for `recipe` against a proven grammar-fact set.
    pub fn new(recipe: PropertyGuardRecipe, proven: &HashSet<Fact>) -> Self {
        Self {
            recipe,
            proven: proven.iter().filter_map(GuardFact::from_grammar_fact).collect(),
            proven_grammar: proven.clone(),
        }
    }

    /// The required facts not in the proven set, in recipe order.
    ///
    /// See [`PropertyGuardRecipe::missing_facts`] for why the comparison is
    /// at the grammar level.
    pub fn missing(&self) -> Vec<GuardFact> {
        self.recipe
            .required_facts()
            .into_iter()
            .filter(|f| match f.to_grammar_fact() {
                None => false,
                Some(g) => !self.proven_grammar.contains(&g),
            })
            .collect()
    }

    /// True when every required fact is proven AND the terminal is sound
    /// behind the recipe's guard set. A recipe with an unsound terminal is
    /// never admitted, however complete its facts are (finding F3).
    pub fn is_admitted(&self) -> bool {
        self.missing().is_empty() && self.recipe.terminal_is_sound()
    }

    /// The specific reason this recipe was not admitted: the first missing
    /// fact, or the unsound terminal. `None` when admitted.
    pub fn reason(&self) -> Option<String> {
        if let Some(f) = self.missing().first() {
            return Some(format!("missing fact {}", f.name()));
        }
        if !self.recipe.terminal_is_sound() {
            return Some(format!(
                "unsound terminal {} for guard set",
                self.recipe.terminal.name()
            ));
        }
        None
    }

    /// The proven facts in the DPS plan's plain-data format. Facts the plan
    /// format cannot name are skipped by `to_fact_ref` (it returns `None`),
    /// never approximated.
    pub fn fact_refs(&self) -> Vec<FactRef> {
        self.proven.iter().filter_map(GuardFact::to_fact_ref).collect()
    }

    /// The proven facts in the canonical grammar format, for the validity
    /// checker.
    pub fn grammar_facts(&self) -> Vec<Fact> {
        self.proven
            .iter()
            .filter_map(GuardFact::to_grammar_fact)
            .collect()
    }
}

/// Convenience: admit `recipe` against a proven grammar-fact set.
pub fn admit(recipe: &PropertyGuardRecipe, proven: &HashSet<Fact>) -> GuardAdmission {
    GuardAdmission::new(recipe.clone(), proven)
}

// ---------------------------------------------------------------------------
// GuardBook: the per-site (shape → recipe) cache the IC and Metal share
// ---------------------------------------------------------------------------

/// One cached (shape, recipe, epoch) entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuardEntry {
    pub shape: ShapeId,
    pub recipe: PropertyGuardRecipe,
    /// The prototype epoch the recipe was validated against.
    pub epoch: GuardEpoch,
}

/// The bounded (shape → recipe) book one IC site keeps beside its handler
/// cache.
///
/// It is *not* a second IC: the handler cache decides which fast path runs,
/// the book records which guard recipe licenses it, so the verifier and
/// Metal's admission can both read the same thing. Bounded by
/// `GUARD_BOOK_MAX_ENTRIES`; learning past the bound is refused (the site is
/// megamorphic and runs the generic helper, which needs no recipe).
#[derive(Debug, Clone, Default)]
pub struct GuardBook {
    entries: Vec<GuardEntry>,
}

impl GuardBook {
    pub fn new() -> Self {
        Self { entries: Vec::new() }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn is_full(&self) -> bool {
        self.entries.len() >= GUARD_BOOK_MAX_ENTRIES
    }

    /// Cache `recipe` for `shape`, taken at the current prototype epoch.
    ///
    /// Returns `false` (and caches nothing) when the book is full — the
    /// caller is megamorphic and must run the generic helper, which is
    /// always correct.
    pub fn learn(&mut self, shape: ShapeId, recipe: PropertyGuardRecipe) -> bool {
        if self.is_full() && self.recipe_for(shape).is_none() {
            return false;
        }
        self.insert(GuardEntry {
            shape,
            recipe,
            epoch: GuardEpoch::current(shape),
        })
    }

    /// Cache one entry verbatim.
    ///
    /// The general form [`GuardBook::learn`] delegates to: an entry replayed
    /// from a cached artifact carries the epoch it was validated at, not the
    /// epoch of the process doing the replay — which is exactly what makes a
    /// stale replay detectable.
    pub fn insert(&mut self, entry: GuardEntry) -> bool {
        if self.is_full() && self.recipe_for(entry.shape).is_none() {
            return false;
        }
        self.entries.retain(|e| e.shape != entry.shape);
        self.entries.push(entry);
        true
    }

    pub fn recipe_for(&self, shape: ShapeId) -> Option<&PropertyGuardRecipe> {
        self.entries
            .iter()
            .find(|e| e.shape == shape)
            .map(|e| &e.recipe)
    }

    pub fn entry_for(&self, shape: ShapeId) -> Option<&GuardEntry> {
        self.entries.iter().find(|e| e.shape == shape)
    }

    /// Every cached (shape, recipe) pair, in learn order.
    pub fn recipes(&self) -> Vec<(ShapeId, &PropertyGuardRecipe)> {
        self.entries.iter().map(|e| (e.shape, &e.recipe)).collect()
    }

    /// Drop the entry for `shape` (its handler was invalidated).
    pub fn forget(&mut self, shape: ShapeId) -> bool {
        let before = self.entries.len();
        self.entries.retain(|e| e.shape != shape);
        self.entries.len() != before
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Drop every entry whose prototype epoch has moved.
    ///
    /// This is the re-check point of the C2 retry rule: a prototype mutation
    /// bumps the shape's epoch, and an entry validated at an older epoch is
    /// stale — its `PrototypeDeps` guard no longer describes the world.
    /// Returns the shapes whose entries were dropped.
    pub fn invalidate_stale_epochs(&mut self) -> Vec<ShapeId> {
        let mut dropped = Vec::new();
        self.entries.retain(|e| {
            if e.epoch.is_current() {
                true
            } else {
                dropped.push(e.shape);
                false
            }
        });
        dropped
    }

    /// Drop every entry whose prototype chain contains `shape`.
    ///
    /// A prototype mutation on any shape in the chain invalidates the whole
    /// chain dependency, so the entry is dropped rather than re-validated.
    pub fn invalidate_prototype(&mut self, shape: ShapeId) -> Vec<ShapeId> {
        let mut dropped = Vec::new();
        self.entries.retain(|e| {
            let depends = e.recipe.guards.iter().any(|g| match g {
                PropertyGuard::PrototypeDeps { chain, .. } => chain.contains(&shape),
                _ => false,
            });
            if depends {
                dropped.push(e.shape);
                false
            } else {
                true
            }
        });
        dropped
    }

    /// The union of every cached recipe's required facts — the fact set this
    /// site's fast paths depend on, which is what Metal's admission consumes.
    pub fn admitted_facts(&self) -> Vec<GuardFact> {
        let mut out: Vec<GuardFact> = Vec::new();
        for e in &self.entries {
            for f in e.recipe.required_facts() {
                if !out.contains(&f) {
                    out.push(f);
                }
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Projection: PC-SSA guard recipes → the shared vocabulary
// ---------------------------------------------------------------------------

/// The PC-SSA-level required guard set for a direct-offset terminal.
///
/// One shorter than [`REQUIRED_DIRECT_GUARDS`]: `StableDescriptor` has no
/// PC-SSA variant because `Guard::GuardOwnProperty` already means "has own
/// property at key **&& descriptor writable**" — the conjunction of the two
/// IC-level guards. The IC vocabulary is finer-grained than the PC-SSA one;
/// this constant is the fold, stated once so the verifier and the emitter
/// cannot disagree about it.
pub const REQUIRED_PCSSA_DIRECT_GUARDS: &[PropertyGuardKind] = &[
    PropertyGuardKind::NonNull,
    PropertyGuardKind::ExactShape,
    PropertyGuardKind::OwnDataProperty,
    PropertyGuardKind::PrototypeDeps,
    PropertyGuardKind::NoUnknownCall,
];

/// The shared-vocabulary kind a PC-SSA `Guard` realizes, if any.
///
/// `None` for the guards outside the property vocabulary (`GuardBounds`,
/// `GuardArrayKind`, `GuardStableBacking`, `GuardGcSafe`, `GuardNotProxy`) —
/// they belong to the T1 element path, not to property specialization.
pub fn pcssa_guard_kind(g: &PcssaGuard) -> Option<PropertyGuardKind> {
    match g {
        PcssaGuard::GuardNotNull { .. } => Some(PropertyGuardKind::NonNull),
        PcssaGuard::GuardShape { .. } => Some(PropertyGuardKind::ExactShape),
        PcssaGuard::GuardPrototypeIntact { .. } => Some(PropertyGuardKind::PrototypeDeps),
        PcssaGuard::GuardOwnProperty { .. } => Some(PropertyGuardKind::OwnDataProperty),
        PcssaGuard::GuardNoReentry => Some(PropertyGuardKind::NoUnknownCall),
        _ => None,
    }
}

/// The shape a PC-SSA recipe's `GuardShape` names.
pub fn pcssa_recipe_shape(recipe: &GuardRecipe) -> Option<ShapeId> {
    recipe.guards.iter().find_map(|g| match g {
        PcssaGuard::GuardShape { expected_shape, .. } => Some(*expected_shape),
        _ => None,
    })
}

/// The shared-vocabulary kinds a PC-SSA recipe carries, in recipe order.
pub fn pcssa_recipe_guard_kinds(recipe: &GuardRecipe) -> Vec<PropertyGuardKind> {
    recipe
        .guards
        .iter()
        .filter_map(pcssa_guard_kind)
        .collect()
}

/// True when a PC-SSA recipe's terminal reads or writes a raw object slot.
pub fn pcssa_recipe_terminal_is_direct(recipe: &GuardRecipe) -> bool {
    matches!(
        recipe.terminal,
        TerminalAction::LoadOffset { .. } | TerminalAction::StoreOffset { .. }
    )
}

/// The PC-SSA-level guards a direct-offset terminal is missing.
pub fn pcssa_recipe_missing_guards(recipe: &GuardRecipe) -> Vec<PropertyGuardKind> {
    if !pcssa_recipe_terminal_is_direct(recipe) {
        return Vec::new();
    }
    let have: Vec<PropertyGuardKind> = pcssa_recipe_guard_kinds(recipe);
    REQUIRED_PCSSA_DIRECT_GUARDS
        .iter()
        .copied()
        .filter(|k| !have.contains(k))
        .collect()
}

/// The invalidation keys a PC-SSA recipe's dependencies name.
///
/// The descriptor key is keyed by the shape the recipe's `GuardShape` names,
/// so a descriptor dependency and the shape it was proven on cannot drift
/// apart. A recipe with no shape guard names no descriptor key — which the
/// verifier reports as a missing guard, not as an uncovered dependency.
pub fn pcssa_recipe_invalidation_keys(recipe: &GuardRecipe) -> Vec<InvalidationKey> {
    let shape = pcssa_recipe_shape(recipe);
    let mut keys: Vec<InvalidationKey> = Vec::new();
    for g in &recipe.guards {
        match g {
            PcssaGuard::GuardNotNull { .. } => {}
            PcssaGuard::GuardShape { expected_shape, .. } => {
                keys.push(InvalidationKey::Shape(*expected_shape));
            }
            PcssaGuard::GuardPrototypeIntact { .. } => {
                if let Some(s) = shape {
                    keys.push(InvalidationKey::PrototypeChain(s));
                }
            }
            PcssaGuard::GuardOwnProperty { key, .. } => {
                if let (Some(s), OpsPropertyKey::Static(k)) = (shape, key) {
                    keys.push(InvalidationKey::Descriptor { shape: s, key: *k });
                }
            }
            PcssaGuard::GuardNoReentry => keys.push(InvalidationKey::NoUnknownCall),
            _ => {}
        }
    }
    keys
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::guards::{InvalidationRegistry, InvalidationTrigger};
    use crate::ir::pcssa::ops::PcPropertyOp;

    fn v(n: u32) -> ValueId {
        ValueId(n)
    }

    fn load_recipe() -> PropertyGuardRecipe {
        PropertyGuardRecipe::property_load(
            v(1),
            ShapeId(7),
            vec![ShapeId(7), ShapeId(3), ShapeId(1)],
            PropertyKey::Static(2),
            24,
            99,
        )
    }

    fn store_recipe() -> PropertyGuardRecipe {
        PropertyGuardRecipe::property_store(
            v(1),
            ShapeId(7),
            vec![ShapeId(7), ShapeId(3)],
            PropertyKey::Static(2),
            24,
            v(9),
            99,
        )
    }

    fn full_facts(recipe: &PropertyGuardRecipe) -> HashSet<Fact> {
        recipe
            .required_facts()
            .iter()
            .filter_map(GuardFact::to_grammar_fact)
            .collect()
    }

    // --- well-formedness of the canonical recipes ---

    #[test]
    fn canonical_load_is_well_formed_and_fully_guarded() {
        let r = load_recipe();
        assert!(r.verify().is_ok(), "{:?}", r.verify());
        assert!(r.terminal_is_sound());
        assert!(r.missing_guards().is_empty());
        assert_eq!(r.guards.len(), 6);
        assert_eq!(r.base(), Some(v(1)));
        // Cheap-first ordering: NonNull and ExactShape precede the rest.
        assert!(r.guards[0].is_cheap() && r.guards[1].is_cheap());
        assert!(!r.guards[2].is_cheap());
        assert_eq!(r.terminal.name(), "direct-load@24");
    }

    #[test]
    fn canonical_store_is_well_formed() {
        let r = store_recipe();
        assert!(r.verify().is_ok(), "{:?}", r.verify());
        assert!(r.terminal_is_sound());
        assert_eq!(r.terminal.name(), "direct-store@24");
    }

    #[test]
    fn fallback_terminals_are_sound_behind_no_guards() {
        let h = PropertyGuardRecipe::helper_fallback(HelperId::GetProperty, 5);
        assert!(h.verify().is_ok());
        assert!(h.terminal_is_sound());
        assert!(h.missing_guards().is_empty());
        assert!(h.required_facts().is_empty());
        assert_eq!(h.terminal.name(), "helper:js.get_property");

        let t = PropertyGuardRecipe::trap_fallback(5);
        assert!(t.verify().is_ok());
        assert!(t.terminal_is_sound());
        assert_eq!(t.terminal.name(), "trap-to-vm#5");
    }

    // --- F3: a valid fact is not a valid rewrite ---

    #[test]
    fn unguarded_direct_offset_is_rejected() {
        let r = PropertyGuardRecipe {
            guards: Vec::new(),
            terminal: GuardTerminal::DirectOffsetLoad { base: v(1), offset: 8 },
            deopt_continuation: 1,
        };
        assert_eq!(r.verify(), Err(RecipeError::UnguardedTerminal));
        assert!(!r.terminal_is_sound());
    }

    #[test]
    fn every_required_guard_is_necessary_for_a_direct_offset() {
        let full = load_recipe();
        // Removed by kind, not by index: the recipe's canonical order puts
        // `PrototypeDeps` before the two descriptor guards, while
        // `REQUIRED_DIRECT_GUARDS` lists them in report order.
        for kind in REQUIRED_DIRECT_GUARDS {
            let mut r = full.clone();
            r.guards.retain(|g| g.kind() != *kind);
            assert_eq!(
                r.verify(),
                Err(RecipeError::MissingGuard(*kind)),
                "dropping {} must be rejected",
                kind.name()
            );
            assert!(!r.terminal_is_sound());
            assert_eq!(r.missing_guards(), vec![*kind]);
        }
    }

    #[test]
    fn dropping_the_prototype_guard_leaves_a_stale_access() {
        // The exact F3 shape: the shape fact still holds, the getter on the
        // prototype is still there, but nothing invalidates the cached slot.
        let mut r = load_recipe();
        r.guards.retain(|g| g.kind() != PropertyGuardKind::PrototypeDeps);
        assert!(!r.terminal_is_sound());
        assert!(r
            .invalidation_keys()
            .iter()
            .all(|k| !matches!(k, InvalidationKey::PrototypeChain(_))));
    }

    #[test]
    fn dropping_the_no_unknown_call_guard_leaves_an_observable_skip() {
        let mut r = load_recipe();
        r.guards.retain(|g| g.kind() != PropertyGuardKind::NoUnknownCall);
        assert!(!r.terminal_is_sound());
        assert!(r
            .invalidation_keys()
            .iter()
            .all(|k| !matches!(k, InvalidationKey::NoUnknownCall)));
    }

    // --- structural rules ---

    #[test]
    fn expensive_guard_before_cheap_is_rejected() {
        let mut r = load_recipe();
        r.guards.swap(0, 2); // NonNull after PrototypeDeps
        assert_eq!(r.verify(), Err(RecipeError::OrderingViolation));
    }

    #[test]
    fn duplicate_guard_for_one_receiver_is_rejected() {
        let mut r = load_recipe();
        // Inserted beside the original so the ordering rule is not what
        // fires: the defect under test is the duplicate itself.
        r.guards.insert(
            2,
            PropertyGuard::ExactShape {
                receiver: v(1),
                shape: ShapeId(7),
            },
        );
        assert_eq!(
            r.verify(),
            Err(RecipeError::DuplicateGuard(PropertyGuardKind::ExactShape))
        );
    }

    #[test]
    fn a_guard_on_another_receiver_is_rejected() {
        let mut r = load_recipe();
        r.guards[1] = PropertyGuard::ExactShape {
            receiver: v(42),
            shape: ShapeId(7),
        };
        assert_eq!(r.verify(), Err(RecipeError::ReceiverMismatch));
    }

    #[test]
    fn an_empty_prototype_chain_is_rejected() {
        let r = PropertyGuardRecipe::property_load(
            v(1),
            ShapeId(7),
            Vec::new(),
            PropertyKey::Static(2),
            24,
            1,
        );
        assert_eq!(r.verify(), Err(RecipeError::UnknownPrototypeChain));
    }

    #[test]
    fn a_dynamic_key_cannot_back_a_direct_offset() {
        let r = PropertyGuardRecipe::property_load(
            v(1),
            ShapeId(7),
            vec![ShapeId(7)],
            PropertyKey::Dynamic,
            24,
            1,
        );
        assert_eq!(r.verify(), Err(RecipeError::DynamicKeyUnsupported));
        // ...but the same key is fine on the generic helper.
        let h = PropertyGuardRecipe::helper_fallback(HelperId::GetElement, 1);
        assert!(h.verify().is_ok());
    }

    // --- invalidation coverage ---

    #[test]
    fn invalidation_keys_name_every_dependency() {
        let r = load_recipe();
        let keys = r.invalidation_keys();
        assert!(keys.contains(&InvalidationKey::Shape(ShapeId(7))));
        assert!(keys.contains(&InvalidationKey::PrototypeChain(ShapeId(7))));
        assert!(keys.contains(&InvalidationKey::PrototypeChain(ShapeId(3))));
        assert!(keys.contains(&InvalidationKey::PrototypeChain(ShapeId(1))));
        assert!(keys.contains(&InvalidationKey::Descriptor {
            shape: ShapeId(7),
            key: 2
        }));
        assert!(keys.contains(&InvalidationKey::NoUnknownCall));
        // A fallback recipe depends on nothing.
        assert!(PropertyGuardRecipe::helper_fallback(HelperId::GetProperty, 1)
            .invalidation_keys()
            .is_empty());
    }

    #[test]
    fn an_empty_registry_reports_every_dependency_uncovered() {
        let r = load_recipe();
        let uncovered = InvalidationRegistry::new().uncovered(&r.invalidation_keys());
        // Shape(7) + three PrototypeChain keys + two Descriptor keys (the
        // own-property and stable-descriptor guards name the same one) +
        // NoUnknownCall.
        assert_eq!(uncovered.len(), 7);
        assert!(uncovered.contains(&InvalidationKey::Shape(ShapeId(7))));
        assert!(uncovered.contains(&InvalidationKey::NoUnknownCall));
    }

    #[test]
    fn a_fully_registered_runtime_covers_every_shape_dependency() {
        let r = load_recipe();
        let mut registry = InvalidationRegistry::new();
        for s in [ShapeId(7), ShapeId(3), ShapeId(1)] {
            registry.register(InvalidationTrigger::ProtoMutation { shape: s });
        }
        registry.register(InvalidationTrigger::ShapeTransition { shape: ShapeId(7) });
        registry.register(InvalidationTrigger::PropertyDelete { shape: ShapeId(7) });
        registry.register(InvalidationTrigger::DescriptorChange { shape: ShapeId(7) });
        // Every shape/prototype/descriptor dependency is covered; the one
        // thing no runtime event retracts is `NoUnknownCall`, which the
        // emitted guard itself enforces.
        assert_eq!(
            registry.uncovered(&r.invalidation_keys()),
            vec![InvalidationKey::NoUnknownCall]
        );
        // A world change retracts everything, including that.
        registry.register(InvalidationTrigger::WorldChange);
        assert!(registry.uncovered(&r.invalidation_keys()).is_empty());
    }

    // --- guard → proof-fact mapping ---

    #[test]
    fn required_facts_mirror_the_guard_set() {
        let r = load_recipe();
        let facts = r.required_facts();
        assert_eq!(facts.len(), 6);
        let kinds: Vec<PropertyGuardKind> = facts.iter().filter_map(|f| f.kind()).collect();
        assert_eq!(
            kinds,
            vec![
                PropertyGuardKind::NonNull,
                PropertyGuardKind::ExactShape,
                PropertyGuardKind::PrototypeDeps,
                PropertyGuardKind::OwnDataProperty,
                PropertyGuardKind::StableDescriptor,
                PropertyGuardKind::NoUnknownCall,
            ]
        );
        assert_eq!(facts[0].subject(), Some(1));
        assert_eq!(facts[5].subject(), None);
        assert_eq!(facts[1].name(), "ExactShape(v1, shape 7)");
        assert_eq!(facts[4].name(), "StableDescriptor(v1, #2)");
    }

    #[test]
    fn grammar_facts_round_trip_through_the_guard_vocabulary() {
        let r = load_recipe();
        for f in r.required_facts() {
            let g = f.to_grammar_fact();
            if f.kind() == Some(PropertyGuardKind::NoUnknownCall) {
                // A region property: checked by the emitted guard, not proven
                // by a producer, so it has no grammar fact to round-trip.
                assert!(g.is_none());
                continue;
            }
            let g = g.expect("every value-level guard fact has a grammar fact");
            // The two descriptor guards fold onto one grammar fact, so the
            // round trip recovers `OwnDataProperty` for both. Every other
            // guard fact round-trips to itself.
            let expected = match f {
                GuardFact::StableDescriptor(..) => {
                    GuardFact::OwnDataProperty(1, PropertyKey::Static(2))
                }
                ref other => other.clone(),
            };
            assert_eq!(GuardFact::from_grammar_fact(&g), Some(expected));
        }
    }

    #[test]
    fn stable_descriptor_folds_onto_the_grammars_own_data_property() {
        // The grammar has one family for "own data property with a stable
        // descriptor"; the guard vocabulary splits it in two. The fold is
        // lossy in the *name* only — both guards project to the same fact,
        // which is why the IC-level set is what admission requires.
        let own = GuardFact::OwnDataProperty(1, PropertyKey::Static(2));
        let stable = GuardFact::StableDescriptor(1, PropertyKey::Static(2));
        assert_eq!(own.to_grammar_fact(), stable.to_grammar_fact());
        assert_eq!(own.family(), FactFamily::OwnDataProperty);
        assert_eq!(stable.family(), FactFamily::OwnDataProperty);
    }

    #[test]
    fn fact_ref_projection_reports_what_it_cannot_name() {
        // The DPS plan format carries no shape/property families, so those
        // facts are reported as unnameable rather than approximated onto a
        // neighbouring variant.
        assert_eq!(
            GuardFact::NonNull(3).to_fact_ref(),
            Some(FactRef::NonNull(3))
        );
        assert_eq!(GuardFact::from_fact_ref(&FactRef::NonNull(3)), Some(GuardFact::NonNull(3)));
        assert_eq!(GuardFact::ExactShape(3, 7).to_fact_ref(), None);
        assert_eq!(GuardFact::OwnDataProperty(3, PropertyKey::Static(2)).to_fact_ref(), None);
        assert_eq!(GuardFact::NoUnknownCall.to_fact_ref(), None);
        assert_eq!(GuardFact::from_fact_ref(&FactRef::InBounds(1, 0, 4)), None);
    }

    #[test]
    fn guard_fact_kinds_cover_the_six_property_guards() {
        let all: Vec<PropertyGuardKind> = PropertyGuardKind::all().to_vec();
        assert_eq!(all.len(), 6);
        for k in &all {
            assert!(!k.name().is_empty());
        }
        // StableBacking is a T1 dependency, not a property guard.
        assert_eq!(GuardFact::StableBacking(1).kind(), None);
        assert_eq!(GuardFact::StableBacking(1).family(), FactFamily::StableBacking);
    }

    // --- admission ---

    #[test]
    fn a_fully_proven_recipe_is_admitted() {
        let r = load_recipe();
        let a = admit(&r, &full_facts(&r));
        assert!(a.is_admitted(), "{:?}", a.reason());
        assert!(a.reason().is_none());
        assert!(a.missing().is_empty());
    }

    #[test]
    fn admission_names_the_first_missing_fact() {
        let r = load_recipe();
        let mut proven = full_facts(&r);
        // Drop the prototype fact: the recipe is not admissible, and the
        // reason names the dependency rather than saying "not optimized".
        proven.retain(|f| !matches!(f, Fact::PrototypeFact(_, _)));
        let a = admit(&r, &proven);
        assert!(!a.is_admitted());
        assert_eq!(a.missing().len(), 1);
        assert_eq!(a.missing()[0].kind(), Some(PropertyGuardKind::PrototypeDeps));
        let reason = a.reason().unwrap();
        assert!(reason.starts_with("missing fact PrototypeDeps"), "{}", reason);
    }

    #[test]
    fn admission_rejects_an_unsound_terminal_even_with_every_fact_proven() {
        // F3 in one assertion: all five facts hold, the terminal still is not
        // admissible, because the guard set does not license it.
        let mut r = load_recipe();
        r.guards.retain(|g| g.kind() != PropertyGuardKind::StableDescriptor);
        let a = admit(&r, &full_facts(&r));
        assert!(!a.is_admitted());
        assert!(a.missing().is_empty());
        let reason = a.reason().unwrap();
        assert!(reason.contains("unsound terminal"), "{}", reason);
    }

    #[test]
    fn admission_fact_refs_carry_only_what_the_plan_format_can_name() {
        let r = load_recipe();
        let a = admit(&r, &full_facts(&r));
        assert_eq!(a.fact_refs(), vec![FactRef::NonNull(1)]);
        // The grammar projection is the richer one and is what the validity
        // checker replays: NonNull + ShapeFact + PrototypeFact +
        // OwnDataProperty (the stable-descriptor guard folds onto it).
        assert_eq!(a.grammar_facts().len(), 4);
    }

    // --- PC-SSA projection ---

    #[test]
    fn to_pcssa_folds_stable_descriptor_into_own_property() {
        let r = load_recipe();
        let p = r.to_pcssa().expect("a direct-offset recipe projects");
        // 6 IC guards → 5 PC-SSA guards: StableDescriptor folds into
        // GuardOwnProperty rather than being emitted twice.
        assert_eq!(p.guards.len(), 5);
        assert_eq!(
            p.guards
                .iter()
                .filter(|g| matches!(g, PcssaGuard::GuardOwnProperty { .. }))
                .count(),
            1
        );
        assert!(pcssa_recipe_missing_guards(&p).is_empty());
        assert!(pcssa_recipe_terminal_is_direct(&p));
        assert_eq!(pcssa_recipe_shape(&p), Some(ShapeId(7)));
        assert!(p.verify().is_ok(), "{:?}", p.verify());
    }

    #[test]
    fn to_pcssa_returns_none_for_the_fallback_terminals() {
        assert!(PropertyGuardRecipe::helper_fallback(HelperId::GetProperty, 1)
            .to_pcssa()
            .is_none());
        assert!(PropertyGuardRecipe::trap_fallback(1).to_pcssa().is_none());
        // PC-SSA expresses "no fast path" by carrying no recipe at all.
    }

    #[test]
    fn to_pc_property_op_builds_get_and_set() {
        let r = load_recipe();
        let op = r
            .to_pc_property_op(InstId(3), v(1), PropertyKey::Static(2), None)
            .expect("projects");
        match op {
            PcPropertyOp::GetProperty {
                inst,
                receiver,
                key,
                recipe,
            } => {
                assert_eq!(inst, InstId(3));
                assert_eq!(receiver, v(1));
                assert_eq!(key, OpsPropertyKey::Static(2));
                assert!(pcssa_recipe_missing_guards(&recipe).is_empty());
            }
            _ => panic!("expected a GetProperty op"),
        }
        let s = store_recipe();
        match s
            .to_pc_property_op(InstId(4), v(1), PropertyKey::Static(2), Some(v(9)))
            .expect("projects")
        {
            PcPropertyOp::SetProperty { value, recipe, .. } => {
                assert_eq!(value, v(9));
                assert!(pcssa_recipe_missing_guards(&recipe).is_empty());
            }
            _ => panic!("expected a SetProperty op"),
        }
    }

    #[test]
    fn the_pcssa_builtin_property_load_is_under_guarded() {
        // Documented, not fixed here: `ir/pcssa/ops.rs::GuardRecipe::
        // property_load` carries four guards and omits `GuardNoReentry`, so
        // the C2 required set is not met. The verifier fails closed on it;
        // the IC layer emits the full set instead.
        let builtin = GuardRecipe::property_load(
            v(1),
            ShapeId(7),
            0xdead_beef,
            OpsPropertyKey::Static(2),
            24,
            99,
        );
        assert_eq!(
            pcssa_recipe_missing_guards(&builtin),
            vec![PropertyGuardKind::NoUnknownCall]
        );
        // Its own cheap `verify()` passes — it checks ordering, not coverage.
        assert!(builtin.verify().is_ok());
    }

    #[test]
    fn pcssa_invalidation_keys_are_keyed_by_the_guarded_shape() {
        let r = load_recipe();
        let keys = pcssa_recipe_invalidation_keys(&r.to_pcssa().unwrap());
        assert!(keys.contains(&InvalidationKey::Shape(ShapeId(7))));
        assert!(keys.contains(&InvalidationKey::PrototypeChain(ShapeId(7))));
        assert!(keys.contains(&InvalidationKey::Descriptor {
            shape: ShapeId(7),
            key: 2
        }));
        assert!(keys.contains(&InvalidationKey::NoUnknownCall));
    }

    #[test]
    fn pcssa_guard_kind_ignores_the_t1_element_guards() {
        assert_eq!(
            pcssa_guard_kind(&PcssaGuard::GuardNotNull { ptr: v(1) }),
            Some(PropertyGuardKind::NonNull)
        );
        assert_eq!(
            pcssa_guard_kind(&PcssaGuard::GuardBounds {
                index: v(1),
                length: v(2)
            }),
            None
        );
        assert_eq!(
            pcssa_guard_kind(&PcssaGuard::GuardStableBacking {
                receiver: v(1),
                cached_ptr: v(2)
            }),
            None
        );
    }

    // --- recipe identity ---

    #[test]
    fn recipe_hash_separates_every_distinguishing_field() {
        let a = load_recipe();
        assert_eq!(a.recipe_hash(), a.clone().recipe_hash());

        let mut b = a.clone();
        b.guards[1] = PropertyGuard::ExactShape {
            receiver: v(1),
            shape: ShapeId(8),
        };
        assert_ne!(a.recipe_hash(), b.recipe_hash());

        let mut c = a.clone();
        c.terminal = GuardTerminal::DirectOffsetLoad {
            base: v(1),
            offset: 32,
        };
        assert_ne!(a.recipe_hash(), c.recipe_hash());

        let mut d = a.clone();
        d.deopt_continuation = 100;
        assert_ne!(a.recipe_hash(), d.recipe_hash());

        let mut e = a.clone();
        e.guards[3] = PropertyGuard::OwnDataProperty {
            receiver: v(1),
            key: PropertyKey::Static(3),
        };
        assert_ne!(a.recipe_hash(), e.recipe_hash());

        let mut f = a.clone();
        f.guards[2] = PropertyGuard::prototype_deps(v(1), vec![ShapeId(7), ShapeId(2)]);
        assert_ne!(a.recipe_hash(), f.recipe_hash());
    }

    // --- GuardBook ---

    #[test]
    fn guard_book_is_bounded_and_refuses_to_outgrow_its_site() {
        let mut book = GuardBook::new();
        assert!(book.is_empty());
        for i in 0..GUARD_BOOK_MAX_ENTRIES {
            let r = PropertyGuardRecipe::property_load(
                v(1),
                ShapeId(i as u16 + 1),
                vec![ShapeId(i as u16 + 1)],
                PropertyKey::Static(0),
                8,
                1,
            );
            assert!(book.learn(ShapeId(i as u16 + 1), r));
        }
        assert!(book.is_full());
        // One more shape is refused: the site is megamorphic and runs the
        // generic helper, which needs no recipe.
        let extra = PropertyGuardRecipe::helper_fallback(HelperId::GetProperty, 1);
        assert!(!book.learn(ShapeId(99), extra));
        assert_eq!(book.len(), GUARD_BOOK_MAX_ENTRIES);
        // Re-learning a known shape still works (it replaces, not grows).
        assert!(book.learn(ShapeId(1), PropertyGuardRecipe::helper_fallback(HelperId::GetProperty, 1)));
        assert_eq!(book.len(), GUARD_BOOK_MAX_ENTRIES);
    }

    #[test]
    fn guard_book_forget_and_clear() {
        let mut book = GuardBook::new();
        let r = load_recipe();
        assert!(book.learn(ShapeId(7), r.clone()));
        assert_eq!(book.recipe_for(ShapeId(7)), Some(&r));
        assert!(book.forget(ShapeId(7)));
        assert!(!book.forget(ShapeId(7)));
        assert!(book.is_empty());
        book.learn(ShapeId(7), r);
        book.clear();
        assert!(book.is_empty());
    }

    #[test]
    fn guard_book_drops_entries_validated_at_a_stale_epoch() {
        let mut book = GuardBook::new();
        book.learn(ShapeId(7), load_recipe());
        let live = GuardEpoch::current(ShapeId(7));
        // Hand-build an entry validated one epoch ago: a prototype mutation
        // has since moved the shape's epoch, so the entry is stale.
        book.entries.push(GuardEntry {
            shape: ShapeId(8),
            recipe: load_recipe(),
            epoch: GuardEpoch::new(ShapeId(8), live.epoch.wrapping_add(1)),
        });
        let dropped = book.invalidate_stale_epochs();
        assert_eq!(dropped, vec![ShapeId(8)]);
        assert_eq!(book.len(), 1);
        assert!(book.recipe_for(ShapeId(7)).is_some());
    }

    #[test]
    fn guard_book_drops_every_entry_whose_chain_contains_the_mutated_shape() {
        let mut book = GuardBook::new();
        // Entry A depends on the chain [7, 3, 1]; entry B on [9, 1].
        book.learn(ShapeId(7), load_recipe());
        book.learn(
            ShapeId(9),
            PropertyGuardRecipe::property_load(
                v(1),
                ShapeId(9),
                vec![ShapeId(9), ShapeId(1)],
                PropertyKey::Static(0),
                8,
                1,
            ),
        );
        assert_eq!(book.len(), 2);
        // A mutation on shape 3 invalidates A only.
        assert_eq!(book.invalidate_prototype(ShapeId(3)), vec![ShapeId(7)]);
        assert_eq!(book.len(), 1);
        // A mutation on the shared root shape 1 invalidates what is left.
        assert_eq!(book.invalidate_prototype(ShapeId(1)), vec![ShapeId(9)]);
        assert!(book.is_empty());
    }

    #[test]
    fn guard_book_admitted_facts_is_the_deduplicated_union() {
        let mut book = GuardBook::new();
        book.learn(ShapeId(7), load_recipe());
        book.learn(
            ShapeId(9),
            PropertyGuardRecipe::property_load(
                v(1),
                ShapeId(9),
                vec![ShapeId(9)],
                PropertyKey::Static(0),
                8,
                1,
            ),
        );
        let facts = book.admitted_facts();
        // 6 guards per recipe, 12 total, minus the shared NonNull(v1) and
        // NoUnknownCall duplicates.
        assert_eq!(facts.len(), 10);
        assert!(facts.contains(&GuardFact::NoUnknownCall));
        assert!(facts.contains(&GuardFact::ExactShape(1, 7)));
        assert!(facts.contains(&GuardFact::ExactShape(1, 9)));
    }

    #[test]
    fn guard_book_learn_records_the_current_epoch() {
        let mut book = GuardBook::new();
        book.learn(ShapeId(11), load_recipe());
        let e = book.entry_for(ShapeId(11)).unwrap();
        assert_eq!(e.shape, ShapeId(11));
        assert!(e.epoch.is_current());
    }
}
