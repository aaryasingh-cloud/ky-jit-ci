//! DPS — whole-program specialization planner (BASELINE.md Phase 9.1, F6).
//!
//! Given the *admitted* PC-SSA program (the Phase-A gate decides which
//! functions exist for the native path at all), the planner picks:
//!
//! * **per function** — native (`JX-Metal`) or bytecode-VM execution, and
//! * **per operation** — a direct, proof-gated lowering or a runtime helper
//!   call.
//!
//! The plan is plain serde data, so the artifact manifest can carry it as a
//! `Metadata` entry (C3); its `plan_hash` binds it to the summaries it was
//! derived from, and each function records its transitive dependency hashes
//! (F6: package compatibility is decided by per-variant build deps, never by
//! process-local identities).
//!
//! Freeze rule (BASELINE.md): no choice is made because it is theoretically
//! nice. Every `Native`/`Direct` decision names the witnesses that justify
//! it, and `crate::verify::dps` independently re-checks each one — a decision
//! whose facts are valid but whose effects are not preserved is rejected (F3).
//!
//! What is *not* here: the fact-driven half of the planner lives in the
//! "Fact-driven planning" section below. It consumes the facts the landed
//! producers established (never trusting them — every one is re-witnessed
//! here and again by the independent checker) and plans the T2 property and
//! T3 call sites in a **side plan** with its own content hash. The main plan
//! above keeps its exact shape and its exact vocabulary, so
//! `crate::verify::dps` keeps verifying exactly what it always verified: an
//! op the T1 package does not model (`GetProp`, `Call`) stays a helper call
//! there, and its fact-driven decision is recorded beside the plan, never
//! inside it.

use crate::ic::guard_recipes::{PropertyGuardKind, REQUIRED_DIRECT_GUARDS};
use crate::ir::facts::grammar::{Fact, FactId, FuncId};
use crate::ir::facts::validity::{DominatorTree, ValidityChecker};
use crate::ir::facts::witness::{check_fact, WitnessContext};
use crate::ir::pcssa::block::Terminator;
use crate::ir::pcssa::{Cfg, EdgeKind, EdgeOrigin};
use crate::ir::pcssa::effects::{EffectSummary, Location, PropertyKey};
use crate::ir::pcssa::facts_producer::{
    FactWitness, ProducedFact, RealmStableIdentities, RealmStableIdentity, ShapeContentHash,
};
use crate::ir::pcssa::ids::{BlockId, InstId, ValueId};
use crate::ir::pcssa::ops::PcOp;
use crate::ir::pcssa::value::ValueDefinition;
use crate::ir::summary::canonical::{verify_summary_record, SummaryRecord};
use crate::ir::summary::deps::{compute_transitive_deps, DependencyGraph, DependencyHash};
use crate::ir::summary::serialize::FunctionSummary;
use crate::ir::summary::t3::{check_callee_contract, CalleeContractError};
use crate::ir::summary::transitive::{SummaryPackage, TransitiveHashError};
use crate::ir::summary::world::{match_world, WorldMatch, WorldPolicy, WorldState};
use crate::ir::summary::world_match::{
    match_summary_world, LoadingWorld, WorldRejectReason, WorldVerdict,
};
use crate::opt::t1_numeric::{
    apply_t1, check_t1_facts, T1Fact, T1PropertyKey, T1Transform,
};
use crate::opt::t2_property::T2SiteKind;
use crate::opt::t3_calls::refined_call_effects;
use crate::verify::PcssaFunction;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;

/// Version of the plan format. Bumped on any breaking change so a cached
/// artifact is never read by a planner that would misread it (C3).
pub const DPS_PLAN_VERSION: u32 = 1;

/// Manifest entry name for the serialized plan (C3 `Metadata` entry).
pub const DPS_MANIFEST_ENTRY_NAME: &str = "dps-plan-v1";

/// Per-function execution choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExecutionChoice {
    /// Lower to JX-MSSA and emit native code.
    Native,
    /// Execute in the bytecode VM (JX-VM).
    Vm,
}

/// Per-operation lowering choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OpChoice {
    /// Direct, proof-gated lowering (raw memory op / unboxed arithmetic).
    Direct,
    /// Runtime helper call — the generic, always-sound path.
    HelperCall,
}

/// Why a choice was made. Always specific: a fallback names the missing
/// witness or the absent package, never "not optimized".
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DecisionReason {
    /// Every required witness is present and verified.
    FactsComplete,
    /// The function was not admitted by the Phase-A gate.
    NotAdmitted,
    /// The world the plan was built against does not match the policy.
    WorldMismatch(String),
    /// Policy forbids native execution outright.
    PolicyForbidsNative,
    /// A required witness is absent (names the family and the value).
    MissingFact(String),
    /// The op has no modeled semantics at all (`PcOp::Other`).
    UnmodeledOp(String),
    /// No admitted specialization package covers the op.
    NoAdmittedPackage(String),
    /// A callee fell back, so this function cannot stay native under the
    /// current policy.
    CalleeNotSpecialized(FuncId),
    /// The native-function budget is exhausted.
    BudgetExhausted,
}

/// Plain-data mirror of a T1 witness, for the serialized plan.
///
/// `T1Fact` carries `&'static str` kinds and is therefore not serde data;
/// the plan stores this mirror instead. The kind vocabulary is closed and
/// interned (`Float64Array` today), so `to_t1_fact` is total for every kind
/// the compiler emits and returns `None` for anything else — which the
/// verifier reports rather than guessing.
///
/// The three shape families carry the **realm-stable** [`ShapeContentHash`]
/// as 32 raw bytes, never the process-local `ShapeId` the grammar payload
/// names (F6/C3): a registry index means nothing outside the process that
/// built the registry, so a plan that serialized one would encode a
/// process-local identity and silently discard unrelated functions. The
/// digest is what two processes building the same shape agree on.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum FactRef {
    NonNull(u32),
    ExactType(u32, String),
    ExactInteger(u32),
    IntRange(u32, i64, i64),
    InBounds(u32, u64, u64),
    StableBacking(u32),
    GcPin(u32),
    TypedArrayKind(u32, String),
    NoAlias(u32, u32),
    NoByteOffsetOverflow(u32, u32, i64),
    LoopPollSafepoint(u32),
    /// Realm-stable shape identity (F6/C3). A proof input only: no T1
    /// transform is licensed by it, so it can never authorize a rewrite.
    ShapeFact(u32, [u8; 32]),
    /// Realm-stable prototype-chain identity (F6/C3).
    PrototypeFact(u32, [u8; 32]),
    /// Own data property at `key`, in a shape with this realm-stable
    /// identity (F6/C3).
    OwnDataProperty(u32, T1PropertyKey, [u8; 32]),
}

impl FactRef {
    /// Mirror a witness into plain data.
    pub fn from_t1_fact(f: &T1Fact) -> Option<FactRef> {
        Some(match f {
            T1Fact::NonNull(v) => FactRef::NonNull(v.0),
            T1Fact::ExactType(v, k) => FactRef::ExactType(v.0, (*k).to_string()),
            T1Fact::ExactInteger(v) => FactRef::ExactInteger(v.0),
            T1Fact::IntRange(v, lo, hi) => FactRef::IntRange(v.0, *lo, *hi),
            T1Fact::InBounds(v, lo, hi) => FactRef::InBounds(v.0, *lo, *hi),
            T1Fact::StableBacking(v) => FactRef::StableBacking(v.0),
            T1Fact::GcPin(v) => FactRef::GcPin(v.0),
            T1Fact::TypedArrayKind(v, k) => FactRef::TypedArrayKind(v.0, (*k).to_string()),
            T1Fact::NoAlias(a, b) => FactRef::NoAlias(a.0, b.0),
            T1Fact::NoByteOffsetOverflow(a, b, s) => FactRef::NoByteOffsetOverflow(a.0, b.0, *s),
            T1Fact::LoopPollSafepoint(v) => FactRef::LoopPollSafepoint(v.0),
            T1Fact::ShapeFact(v, h) => FactRef::ShapeFact(v.0, h.0),
            T1Fact::PrototypeFact(v, h) => FactRef::PrototypeFact(v.0, h.0),
            T1Fact::OwnDataProperty(v, k, h) => FactRef::OwnDataProperty(v.0, *k, h.0),
        })
    }

    /// Recover the witness. `None` for an unknown kind string — the caller
    /// must treat that as "not witnessed", never as a guess.
    pub fn to_t1_fact(&self) -> Option<T1Fact> {
        let vid = |n: u32| ValueId(n);
        Some(match self {
            FactRef::NonNull(v) => T1Fact::NonNull(vid(*v)),
            FactRef::ExactType(v, k) => match k.as_str() {
                "Float64Array" => T1Fact::ExactType(vid(*v), "Float64Array"),
                _ => return None,
            },
            FactRef::ExactInteger(v) => T1Fact::ExactInteger(vid(*v)),
            FactRef::IntRange(v, lo, hi) => T1Fact::IntRange(vid(*v), *lo, *hi),
            FactRef::InBounds(v, lo, hi) => T1Fact::InBounds(vid(*v), *lo, *hi),
            FactRef::StableBacking(v) => T1Fact::StableBacking(vid(*v)),
            FactRef::GcPin(v) => T1Fact::GcPin(vid(*v)),
            FactRef::TypedArrayKind(v, k) => match k.as_str() {
                "Float64Array" => T1Fact::TypedArrayKind(vid(*v), "Float64Array"),
                _ => return None,
            },
            FactRef::NoAlias(a, b) => T1Fact::NoAlias(vid(*a), vid(*b)),
            FactRef::NoByteOffsetOverflow(a, b, s) => {
                T1Fact::NoByteOffsetOverflow(vid(*a), vid(*b), *s)
            }
            FactRef::LoopPollSafepoint(v) => T1Fact::LoopPollSafepoint(vid(*v)),
            // The reserved all-zero digest is the explicit "no identity"
            // marker, not a digest: a plan that carries one is claiming an
            // identity it does not have, so it round-trips to nothing.
            FactRef::ShapeFact(v, h) => {
                T1Fact::ShapeFact(vid(*v), shape_content_hash(*h)?)
            }
            FactRef::PrototypeFact(v, h) => {
                T1Fact::PrototypeFact(vid(*v), shape_content_hash(*h)?)
            }
            FactRef::OwnDataProperty(v, k, h) => {
                T1Fact::OwnDataProperty(vid(*v), *k, shape_content_hash(*h)?)
            }
        })
    }
}

/// The realm-stable digest a plan's 32 bytes name, or `None` for the reserved
/// no-identity marker.
///
/// [`ShapeContentHash::ZERO`] is what an unregistered shape would hash to if
/// the fail-closed `None` were flattened, so it is reserved as an explicit
/// "no identity" — and a serialized fact carrying it is refused here rather
/// than read as a digest.
fn shape_content_hash(bytes: [u8; 32]) -> Option<ShapeContentHash> {
    let h = ShapeContentHash(bytes);
    if h.is_zero() {
        None
    } else {
        Some(h)
    }
}

/// One operation's plan entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpPlan {
    pub inst: InstId,
    pub choice: OpChoice,
    pub reason: DecisionReason,
    /// Witnesses a `Direct` entry relies on (empty for a helper call).
    pub facts: Vec<FactRef>,
    /// Effect fields the direct lowering removes. The verifier checks each
    /// one was actually set in the source effects and is licensed by the
    /// witnesses above (F3: the effect must be preserved, not just the fact).
    pub dropped: Vec<String>,
}

/// One function's plan entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FunctionPlan {
    pub func_id: FuncId,
    pub choice: ExecutionChoice,
    pub reason: DecisionReason,
    /// Per-operation plans, in instruction-id order.
    pub ops: Vec<OpPlan>,
    /// Transitive dependency hashes (F6) — the per-variant build deps.
    pub dep_hashes: Vec<[u8; 32]>,
    pub direct_ops: u32,
    pub helper_ops: u32,
}

/// The whole-program plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DpsPlan {
    pub version: u32,
    /// Keyed by `FuncId`; `BTreeMap` so serialization is deterministic.
    pub functions: BTreeMap<FuncId, FunctionPlan>,
    /// Content hash over every other field (see [`compute_dps_hash`]).
    pub plan_hash: [u8; 32],
}

/// Aggregate counts, for reports and admission gates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DpsStats {
    pub native_functions: u32,
    pub vm_functions: u32,
    pub direct_ops: u32,
    pub helper_ops: u32,
}

/// Which specialization packages this build admits. Only T1 numeric has
/// landed and been verified; the rest are deliberately absent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum AdmittedPackage {
    T1Numeric,
}

/// What the current package allows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DpsPolicy {
    pub allow_native: bool,
    /// Hard cap on native functions (`None` = uncapped).
    pub max_native_functions: Option<usize>,
    /// A native function may only call native functions: no native→VM
    /// transfer inside one specialized unit.
    pub require_native_callees: bool,
    pub admitted_packages: Vec<AdmittedPackage>,
    pub world: crate::ir::summary::world::WorldPolicy,
}

impl Default for DpsPolicy {
    fn default() -> Self {
        Self {
            allow_native: true,
            max_native_functions: None,
            require_native_callees: true,
            admitted_packages: vec![AdmittedPackage::T1Numeric],
            world: crate::ir::summary::world::WorldPolicy {
                allowed_mutations: Vec::new(),
                version: 1,
            },
        }
    }
}

/// One function's planner input: admission, call graph, facts, effects, ops.
#[derive(Debug, Clone)]
pub struct DpsFunctionInput {
    pub func_id: FuncId,
    /// Admitted by the Phase-A gate (structural/dominance/effects verified).
    pub admitted: bool,
    /// Direct call targets.
    pub callees: Vec<FuncId>,
    /// The fact set the T1 package works with.
    pub facts: HashSet<T1Fact>,
    /// Source (pre-transform) effect summaries.
    pub effects: HashMap<InstId, EffectSummary>,
    /// The function's ops, keyed by instruction.
    pub ops: BTreeMap<InstId, PcOp>,
}

/// The admitted program the planner sees.
#[derive(Debug, Clone)]
pub struct DpsInput<'a> {
    pub functions: &'a BTreeMap<FuncId, DpsFunctionInput>,
    pub world_state: &'a WorldState,
    /// Call graph + summaries, for transitive dependency hashes (F6).
    pub summaries: &'a DependencyGraph,
}

/// Effect fields a refinement may only ever remove. Mirrors
/// `crate::verify::t1_numeric::EFFECT_FIELDS` (the verifier owns the
/// authoritative list; this copy exists so `ir` does not depend on `verify`).
const EFFECT_FIELDS: &[(&str, fn(&EffectSummary) -> bool)] = &[
    ("may_call_user_code", |e| e.may_call_user_code),
    ("may_call_host", |e| e.may_call_host),
    ("may_reenter", |e| e.may_reenter),
    ("may_throw", |e| e.may_throw),
    ("may_allocate", |e| e.may_allocate),
    ("may_safepoint", |e| e.may_safepoint),
    ("may_suspend", |e| e.may_suspend),
    ("may_access_shared_memory", |e| e.may_access_shared_memory),
];

/// The fields a direct lowering removed, in deterministic order.
///
/// Shared with `crate::verify::dps`, which re-runs `apply_t1` itself and
/// compares against the plan's claim: the *derivation* is independent, this
/// is only the field-name vocabulary.
pub fn dropped_fields(before: &EffectSummary, after: &EffectSummary) -> Vec<String> {
    EFFECT_FIELDS
        .iter()
        .filter(|(_, get)| get(before) && !get(after))
        .map(|(name, _)| (*name).to_string())
        .collect()
}

/// Is `op` covered by the T1 numeric package?
fn t1_eligible(op: &PcOp) -> bool {
    matches!(
        op,
        PcOp::TypedArrayLoad { .. }
            | PcOp::TypedArrayStore { .. }
            | PcOp::Add { .. }
            | PcOp::Sub { .. }
            | PcOp::Mul { .. }
            | PcOp::CheckedAdd { .. }
            | PcOp::CheckedMul { .. }
    )
}

/// The candidate T1 transform for `op`, or `None` when the op is not
/// T1-eligible.
fn candidate(op: &PcOp, inst: InstId, facts: &HashSet<T1Fact>) -> Option<T1Transform> {
    let declared = |subjects: &[ValueId]| -> Vec<T1Fact> {
        let mut v: Vec<T1Fact> = facts
            .iter()
            .filter(|f| fact_mentions(f, subjects))
            .copied()
            .collect();
        v.sort();
        v
    };
    match op {
        PcOp::TypedArrayLoad { arr, idx } => Some(T1Transform::TypedArrayLoadToRaw {
            inst,
            buffer: *arr,
            index: *idx,
            facts: declared(&[*arr, *idx]),
        }),
        PcOp::TypedArrayStore { arr, idx, val } => Some(T1Transform::TypedArrayStoreToRaw {
            inst,
            buffer: *arr,
            index: *idx,
            value: *val,
            facts: declared(&[*arr, *idx, *val]),
        }),
        PcOp::Add { a, b }
        | PcOp::Sub { a, b }
        | PcOp::Mul { a, b }
        | PcOp::CheckedAdd { a, b }
        | PcOp::CheckedMul { a, b } => Some(T1Transform::IntArithUnbox {
            inst,
            facts: declared(&[*a, *b]),
        }),
        _ => None,
    }
}

fn fact_mentions(f: &T1Fact, subjects: &[ValueId]) -> bool {
    let hit = |v: ValueId| subjects.contains(&v);
    match f {
        T1Fact::NonNull(v)
        | T1Fact::ExactType(v, _)
        | T1Fact::ExactInteger(v)
        | T1Fact::IntRange(v, ..)
        | T1Fact::InBounds(v, ..)
        | T1Fact::StableBacking(v)
        | T1Fact::GcPin(v)
        | T1Fact::TypedArrayKind(v, _)
        | T1Fact::LoopPollSafepoint(v)
        | T1Fact::ShapeFact(v, _)
        | T1Fact::PrototypeFact(v, _)
        | T1Fact::OwnDataProperty(v, _, _) => hit(*v),
        T1Fact::NoAlias(a, b) => hit(*a) || hit(*b),
        T1Fact::NoByteOffsetOverflow(v, _, _) => hit(*v),
    }
}

/// A short, deterministic description of a witness, for `DecisionReason`.
///
/// Shared with `crate::verify::dps` so a recorded `MissingFact` reason can be
/// matched against the independently re-derived missing set. Diagnostic
/// formatting only — never a decision.
pub fn describe_fact(f: &T1Fact) -> String {
    match f {
        T1Fact::NonNull(v) => format!("NonNull(ValueId({}))", v.0),
        T1Fact::ExactType(v, k) => format!("ExactType(ValueId({}), {k})", v.0),
        T1Fact::ExactInteger(v) => format!("ExactInteger(ValueId({}))", v.0),
        T1Fact::IntRange(v, lo, hi) => format!("IntRange(ValueId({}), {lo}, {hi})", v.0),
        T1Fact::InBounds(v, lo, hi) => format!("InBounds(ValueId({}), {lo}, {hi})", v.0),
        T1Fact::StableBacking(v) => format!("StableBacking(ValueId({}))", v.0),
        T1Fact::GcPin(v) => format!("GcPin(ValueId({}))", v.0),
        T1Fact::TypedArrayKind(v, k) => format!("TypedArrayKind(ValueId({}), {k})", v.0),
        T1Fact::NoAlias(a, b) => format!("NoAlias(ValueId({}), ValueId({}))", a.0, b.0),
        T1Fact::NoByteOffsetOverflow(a, b, s) => {
            format!("NoByteOffsetOverflow(ValueId({}), ValueId({}), {s})", a.0, b.0)
        }
        T1Fact::LoopPollSafepoint(v) => format!("LoopPollSafepoint(ValueId({}))", v.0),
        T1Fact::ShapeFact(v, h) => {
            format!("ShapeFact(ValueId({}), {})", v.0, h.to_hex())
        }
        T1Fact::PrototypeFact(v, h) => {
            format!("PrototypeFact(ValueId({}), {})", v.0, h.to_hex())
        }
        T1Fact::OwnDataProperty(v, k, h) => {
            format!("OwnDataProperty(ValueId({}), {k}, {})", v.0, h.to_hex())
        }
    }
}

/// The fact set the planner works with: the input facts plus the one legal
/// derivation the T1 package makes (`TypedArrayKind` *is* the exact-type
/// witness for a typed array — the same claim in the shape the witness
/// checker consumes). Mirrors `opt::t1_pass::build_fact_set`; nothing else is
/// ever invented, so a fact the producers did not derive is a helper call.
fn working_facts(facts: &HashSet<T1Fact>) -> HashSet<T1Fact> {
    let mut out = facts.clone();
    let derived: Vec<T1Fact> = out
        .iter()
        .filter_map(|f| match f {
            T1Fact::TypedArrayKind(arr, kind) => Some(T1Fact::ExactType(*arr, *kind)),
            _ => None,
        })
        .collect();
    out.extend(derived);
    out
}

/// Plan one function's operations. Deterministic: instructions in id order.
fn plan_ops(func: &DpsFunctionInput, policy: &DpsPolicy) -> Vec<OpPlan> {
    let t1_admitted = policy
        .admitted_packages
        .contains(&AdmittedPackage::T1Numeric);
    let facts = working_facts(&func.facts);
    let mut ops = Vec::new();
    for (&inst, op) in &func.ops {
        if t1_admitted {
            if let Some(t) = candidate(op, inst, &facts) {
                match check_t1_facts(&t, &facts, &func.effects) {
                    Ok(()) => {
                        let after = apply_t1(&t, &func.effects);
                        let dropped = match (func.effects.get(&inst), after.as_ref().and_then(|m| m.get(&inst))) {
                            (Some(before), Some(after)) => dropped_fields(before, after),
                            _ => Vec::new(),
                        };
                        let facts: Vec<FactRef> = t
                            .facts()
                            .iter()
                            .filter_map(FactRef::from_t1_fact)
                            .collect();
                        ops.push(OpPlan {
                            inst,
                            choice: OpChoice::Direct,
                            reason: DecisionReason::FactsComplete,
                            facts,
                            dropped,
                        });
                        continue;
                    }
                    Err(missing) => {
                        let first = missing
                            .first()
                            .map(describe_fact)
                            .unwrap_or_else(|| "unknown".to_string());
                        ops.push(OpPlan {
                            inst,
                            choice: OpChoice::HelperCall,
                            reason: DecisionReason::MissingFact(first),
                            facts: Vec::new(),
                            dropped: Vec::new(),
                        });
                        continue;
                    }
                }
            }
        }
        // Not covered by an admitted package. An eligible op only reaches
        // here when the package itself is not admitted (otherwise the
        // candidate branch above handled it), so the reason names the absent
        // package — never a witness the op does have.
        let reason = match op {
            PcOp::Other => DecisionReason::UnmodeledOp("PcOp::Other".to_string()),
            _ if t1_eligible(op) => {
                DecisionReason::NoAdmittedPackage("T1Numeric".to_string())
            }
            _ => DecisionReason::NoAdmittedPackage(format!("{op:?}")),
        };
        ops.push(OpPlan {
            inst,
            choice: OpChoice::HelperCall,
            reason,
            facts: Vec::new(),
            dropped: Vec::new(),
        });
    }
    ops
}

/// Content hash over every field of the plan except `plan_hash` itself.
pub fn compute_dps_hash(plan: &DpsPlan) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"jx-dps-plan-v1");
    hasher.update(&bincode::serialize(&DpsPlan {
        version: plan.version,
        functions: plan.functions.clone(),
        plan_hash: [0u8; 32],
    }).unwrap_or_default());
    hasher.finalize().into()
}

impl DpsPlan {
    /// Serialize the plan to its canonical bincode form (artifact payload).
    pub fn to_bytes(&self) -> Vec<u8> {
        bincode::serialize(self).unwrap_or_default()
    }

    /// Decode a plan. Does NOT verify `plan_hash` — callers compare against
    /// [`compute_dps_hash`].
    pub fn from_bytes(bytes: &[u8]) -> Option<DpsPlan> {
        bincode::deserialize(bytes).ok()
    }

    /// The manifest entry `(name, bytes)` for this plan (C3 `Metadata`).
    pub fn manifest_entry(&self) -> (String, Vec<u8>) {
        (DPS_MANIFEST_ENTRY_NAME.to_string(), self.to_bytes())
    }

    /// Content hash of the serialized plan, for the manifest entry hash.
    pub fn manifest_hash(&self) -> [u8; 32] {
        *blake3::hash(&self.to_bytes()).as_bytes()
    }

    /// Aggregate counts.
    pub fn stats(&self) -> DpsStats {
        let mut s = DpsStats::default();
        for f in self.functions.values() {
            match f.choice {
                ExecutionChoice::Native => s.native_functions += 1,
                ExecutionChoice::Vm => s.vm_functions += 1,
            }
            s.direct_ops += f.direct_ops;
            s.helper_ops += f.helper_ops;
        }
        s
    }

    /// The plan entry for `func`, if any.
    pub fn function(&self, func_id: FuncId) -> Option<&FunctionPlan> {
        self.functions.get(&func_id)
    }
}

/// Plan the whole admitted program.
///
/// Deterministic: functions are visited in `FuncId` order, the callee
/// fixpoint is bounded by the function count, and the native budget is filled
/// in the same order — so the same input always yields the same plan.
pub fn plan_dps(input: &DpsInput, policy: &DpsPolicy) -> DpsPlan {
    let world_match = match_world(&policy.world, input.world_state);
    let mut func_ids: Vec<FuncId> = input.functions.keys().copied().collect();
    func_ids.sort_by_key(|f| f.0);

    // Pass 1: per-function op plans + local native eligibility.
    let mut op_plans: BTreeMap<FuncId, Vec<OpPlan>> = BTreeMap::new();
    let mut local_native: BTreeMap<FuncId, DecisionReason> = BTreeMap::new();
    for fid in &func_ids {
        let Some(func) = input.functions.get(fid) else { continue };
        let ops = plan_ops(func, policy);
        let reason = if !func.admitted {
            DecisionReason::NotAdmitted
        } else if !policy.allow_native {
            DecisionReason::PolicyForbidsNative
        } else if !matches!(world_match, WorldMatch::Match) {
            DecisionReason::WorldMismatch(describe_world_mismatch(&world_match))
        } else if let Some(op) = ops.iter().find(|o| matches!(o.reason, DecisionReason::UnmodeledOp(_))) {
            // An op with no modeled semantics cannot be specialized at all.
            match &op.reason {
                DecisionReason::UnmodeledOp(s) => DecisionReason::UnmodeledOp(s.clone()),
                _ => DecisionReason::UnmodeledOp("PcOp::Other".to_string()),
            }
        } else {
            DecisionReason::FactsComplete
        };
        local_native.insert(*fid, reason);
        op_plans.insert(*fid, ops);
    }

    // Pass 2: transitive fixpoint — a native function may only call native
    // functions when the policy requires it. Bounded by the function count,
    // so this always terminates.
    if policy.require_native_callees {
        for _ in 0..=func_ids.len() {
            let mut changed = false;
            for fid in &func_ids {
                if !matches!(local_native.get(fid), Some(DecisionReason::FactsComplete)) {
                    continue;
                }
                let Some(func) = input.functions.get(fid) else { continue };
                let mut callees: Vec<FuncId> = func.callees.iter().copied().collect();
                callees.sort_by_key(|c| c.0);
                for callee in callees {
                    let callee_native = matches!(
                        local_native.get(&callee),
                        Some(DecisionReason::FactsComplete)
                    );
                    if !callee_native {
                        local_native.insert(*fid, DecisionReason::CalleeNotSpecialized(callee));
                        changed = true;
                        break;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    // Pass 3: native budget, filled in FuncId order.
    let mut native_used = 0usize;
    let mut final_reason: BTreeMap<FuncId, DecisionReason> = BTreeMap::new();
    for fid in &func_ids {
        let reason = match local_native.get(fid) {
            Some(DecisionReason::FactsComplete) => {
                if let Some(max) = policy.max_native_functions {
                    if native_used >= max {
                        DecisionReason::BudgetExhausted
                    } else {
                        native_used += 1;
                        DecisionReason::FactsComplete
                    }
                } else {
                    DecisionReason::FactsComplete
                }
            }
            other => other.cloned().unwrap_or(DecisionReason::NotAdmitted),
        };
        final_reason.insert(*fid, reason);
    }

    // Assemble.
    let mut functions: BTreeMap<FuncId, FunctionPlan> = BTreeMap::new();
    for fid in &func_ids {
        let ops = op_plans.remove(fid).unwrap_or_default();
        let direct_ops = ops.iter().filter(|o| o.choice == OpChoice::Direct).count() as u32;
        let helper_ops = ops.len() as u32 - direct_ops;
        let dep_hashes: Vec<[u8; 32]> = compute_transitive_deps(input.summaries, *fid)
            .into_iter()
            .map(|DependencyHash(h)| h)
            .collect();
        let reason = final_reason
            .get(fid)
            .cloned()
            .unwrap_or(DecisionReason::NotAdmitted);
        let choice = if matches!(reason, DecisionReason::FactsComplete) {
            ExecutionChoice::Native
        } else {
            ExecutionChoice::Vm
        };
        functions.insert(
            *fid,
            FunctionPlan {
                func_id: *fid,
                choice,
                reason,
                ops,
                dep_hashes,
                direct_ops,
                helper_ops,
            },
        );
    }

    let mut plan = DpsPlan {
        version: DPS_PLAN_VERSION,
        functions,
        plan_hash: [0u8; 32],
    };
    plan.plan_hash = compute_dps_hash(&plan);
    plan
}

fn describe_world_mismatch(m: &WorldMatch) -> String {
    match m {
        WorldMatch::Mismatch { reason } => reason.clone(),
        WorldMatch::Unknown => "world state never recorded".to_string(),
        WorldMatch::Match => "match".to_string(),
    }
}

// ---------------------------------------------------------------------------
// Fact-driven planning — BASELINE finding F3.
// ---------------------------------------------------------------------------
//
// The planner above is driven by the fact set the caller hands it. This
// section adds the fact-aware planner: the same three-pass algorithm, but the
// per-function T1 fact set is first augmented with the facts the landed
// producers established — every one re-witnessed here, never trusted — and
// the property/call sites the T2/T3 passes covered are planned in a *side
// plan* carrying its own content hash.
//
// Why a side plan and not more `OpPlan` entries: `OpPlan`'s `DecisionReason`
// vocabulary is matched exhaustively by `crate::verify::dps` (read-only), and
// an op the T1 package does not model (`GetProp`, `Call`) must stay a helper
// call there. The fact-driven decisions therefore live beside the main plan,
// never inside it.
//
// Freeze rule (BASELINE.md): every `Direct` decision names the fact ids that
// justify it and the effect fields it removes, and [`verify_dps_facts`]
// re-derives all of them independently — it never calls back into the
// planner.

/// Version of the fact side-plan format. Bumped on any breaking change so a
/// cached artifact is never read by a planner that would misread it (C3).
pub const DPS_FACT_PLAN_VERSION: u32 = 1;

/// Manifest entry name for the serialized fact side-plan (C3 `Metadata`).
pub const DPS_FACT_MANIFEST_ENTRY_NAME: &str = "dps-fact-plan-v1";

/// Domain separator for the side-plan content hash. Distinct from the main
/// plan's `b"jx-dps-plan-v1"` so the two hashes can never be confused.
const FACT_HASH_DOMAIN: &[u8] = b"jx-dps-fact-plan-v1";

/// Plain-data mirror of a [`FactWitness`], for the serialized side plan.
///
/// `FactWitness` is not serde data (it is producer-side evidence), so the
/// plan stores this mirror instead. Every field round-trips exactly: the
/// mirror is a structural copy, never an interpretation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlanWitness {
    /// Re-derive from the defining op at `inst`.
    DefiningOp { inst: InstId },
    /// An integer constant at `inst`; replay checks it lies inside the claim.
    Constant { inst: InstId, value: i64 },
    /// A counted-loop induction variable (self-contained arithmetic
    /// evidence the checker recomputes and re-grounds in the loop).
    LoopBound {
        header: BlockId,
        iv: ValueId,
        init: i64,
        step: i64,
        bound: i64,
        inclusive: bool,
    },
}

impl PlanWitness {
    /// Mirror producer-side evidence into plain data.
    pub fn from_fact_witness(w: &FactWitness) -> Self {
        match w {
            FactWitness::DefiningOp { inst } => PlanWitness::DefiningOp { inst: *inst },
            FactWitness::Constant { inst, value } => PlanWitness::Constant {
                inst: *inst,
                value: *value,
            },
            FactWitness::LoopBound {
                header,
                iv,
                init,
                step,
                bound,
                inclusive,
            } => PlanWitness::LoopBound {
                header: *header,
                iv: *iv,
                init: *init,
                step: *step,
                bound: *bound,
                inclusive: *inclusive,
            },
        }
    }
}

/// One established fact in the side plan: the grammar fact, the evidence
/// behind it, and the `FactId` it serializes under in the C3 proof package.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanFact {
    pub id: FactId,
    pub fact: Fact,
    pub witness: PlanWitness,
}

/// One property site's T2 outcome, as the fact-aware planner consumes it.
///
/// The planner does not re-run T2: it consumes the site and the grammar facts
/// the pass attached, then independently re-witnesses every one of them. A
/// site with no attached facts is a *guarded* rewrite — direct-offset access
/// standing on its runtime guards alone, with no static proof — and the
/// planner records it as a helper call, because there is no witness to name.
#[derive(Debug, Clone)]
pub struct DpsPropertySite {
    pub inst: InstId,
    pub kind: T2SiteKind,
    /// The receiver the guards run on and the terminal's base.
    pub receiver: ValueId,
    /// The resolved static key (`Dynamic` can never pin a descriptor).
    pub key: PropertyKey,
    /// The stored value (`Store` only).
    pub value: Option<ValueId>,
    /// The grammar facts the rewrite relies on, in canonical order.
    pub facts: Vec<Fact>,
    /// The direct offset the terminal names; `None` for a generic fallback.
    pub offset: Option<usize>,
}

/// One call site's T3 outcome, as the fact-aware planner consumes it.
#[derive(Debug, Clone)]
pub struct DpsCallSite {
    pub inst: InstId,
    pub callee: ValueId,
    pub args: Vec<ValueId>,
    /// The proven call target, when the pass established one.
    pub target: Option<FuncId>,
    /// The grammar facts the pass attached (`Fact::CallTarget`, ...).
    pub facts: Vec<Fact>,
}

/// One function's fact-side planner input.
#[derive(Debug, Clone)]
pub struct DpsFactFunctionInput<'a> {
    pub func_id: FuncId,
    /// The PC-SSA image the facts were produced from — the source the
    /// independent re-witnessing reads, never the producer's claims.
    pub func: &'a PcssaFunction,
    /// Produced facts with their replayable witnesses.
    pub produced: Vec<ProducedFact>,
    /// T2 property sites discovered in this function.
    pub property_sites: Vec<DpsPropertySite>,
    /// T3 call sites discovered in this function.
    pub call_sites: Vec<DpsCallSite>,
    /// The realm-stable identities the same producer run published beside its
    /// shape / prototype facts (F6/C3).
    ///
    /// The two halves are one claim and travel together: the grammar payload
    /// carries the process-local `ShapeId` the in-process consumers need, and
    /// this table carries the content-derived digest that survives a process
    /// boundary. Without it a shape family cannot be projected onto the T1
    /// vocabulary at all — which is the fail-closed direction, since a
    /// projection that invented a digest would be a forged identity.
    pub identities: RealmStableIdentities,
}

/// The fact basis the fact-aware planner consumes.
#[derive(Debug, Clone)]
pub struct DpsFactInput<'a> {
    pub functions: &'a BTreeMap<FuncId, DpsFactFunctionInput<'a>>,
    /// The world the package was built against, and the current policy.
    ///
    /// F6/C3: the shape / property / prototype / call-target families encode
    /// process-local identities. Without an established world match they
    /// license nothing, so the planner establishes no fact from them.
    pub world_state: &'a WorldState,
    pub world_policy: &'a WorldPolicy,
}

/// Which kind of site a side-plan entry covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FactSiteKind {
    PropertyLoad,
    PropertyStore,
    Call,
}

/// Per-site lowering choice in the side plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FactOpChoice {
    /// Direct, proof-gated lowering (direct-offset access / checked direct
    /// call).
    Direct,
    /// Runtime helper call — the generic, always-sound path.
    HelperCall,
}

/// Why a side-plan choice was made. Always specific: a fallback names the
/// missing witness or the broken contract, never "not optimized".
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum FactDecisionReason {
    /// Every required witness is present and independently re-derived.
    FactsComplete,
    /// A required witness is absent (names the family and the subject).
    MissingFact(String),
    /// The callee's effect summary is internally inconsistent, so it cannot
    /// license a direct call (F3: an under-declared summary would let the
    /// direct call drop an effect the callee actually has).
    CalleeContract(String),
    /// The site has no static proof at all (a guarded-only rewrite).
    NoStaticProof,
    /// The function image cannot support fact re-derivation.
    GateUnavailable(String),
}

/// One site's side-plan entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FactSitePlan {
    pub inst: InstId,
    pub kind: FactSiteKind,
    pub choice: FactOpChoice,
    pub reason: FactDecisionReason,
    /// Proof-package fact ids a `Direct` entry relies on (empty otherwise).
    pub facts: Vec<FactId>,
    /// Effect fields the direct lowering removes. Uses the same eight-name
    /// vocabulary as [`dropped_fields`], which the verifier re-derives.
    pub dropped: Vec<String>,
}

/// One function's side-plan entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FunctionFactPlan {
    pub func_id: FuncId,
    /// Site entries, in instruction-id order.
    pub sites: Vec<FactSitePlan>,
    /// Every fact established for this function, with its witness, in
    /// `FactId` order — the function's proof-package record.
    pub established: Vec<PlanFact>,
    /// The T1 facts the established grammar facts contributed that the
    /// function's input fact set did not already carry. The main plan is
    /// planned from `working_facts(input) ∪ these`; recording the *delta*
    /// (not the whole basis) keeps the round-trip through [`FactRef`] exact,
    /// because the projection only ever produces mirrorable variants.
    pub t1_added: Vec<FactRef>,
    pub direct_sites: u32,
    pub helper_sites: u32,
}

/// The whole-program fact side plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DpsFactPlan {
    pub version: u32,
    /// Keyed by `FuncId`; `BTreeMap` so serialization is deterministic.
    pub functions: BTreeMap<FuncId, FunctionFactPlan>,
    /// Content hash over every other field (see [`compute_fact_hash`]).
    pub fact_hash: [u8; 32],
}

/// Aggregate counts, for reports and admission gates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DpsFactStats {
    /// Functions with at least one established fact.
    pub functions_with_facts: u32,
    pub direct_sites: u32,
    pub helper_sites: u32,
    pub established_facts: u32,
}

// ---- CFG / positional maps, re-derived from the function image ----

/// The successor blocks of a terminator.
///
/// `PcssaFunction` carries no edge list (edges live in `Cfg`), so the
/// successor relation is read off each terminator — the same derivation
/// `opt::escape` makes. Edge *kind* is irrelevant to dominance, so the
/// rebuilt CFG is only ever used to compute a dominator tree.
fn terminator_successors(t: &Terminator) -> Vec<BlockId> {
    match t {
        Terminator::Jump { target } => vec![*target],
        Terminator::CondBranch {
            then, r#else, ..
        } => vec![*then, *r#else],
        Terminator::Switch {
            cases, default, ..
        } => {
            let mut v: Vec<BlockId> = cases.iter().map(|(_, b)| *b).collect();
            v.push(*default);
            v
        }
        Terminator::TryEnter {
            body,
            catch,
            finally,
        } => {
            let mut v = vec![*body, *catch];
            if let Some(f) = finally {
                v.push(*f);
            }
            v
        }
        Terminator::Return { .. } | Terminator::Throw { .. } | Terminator::Unreachable => {
            Vec::new()
        }
    }
}

/// Rebuild the CFG of `func` from its block/terminator image.
///
/// Blocks are allocated so a block's index equals its raw id, which is what
/// `compute_dominators`' entry assumption (`BlockId(0)`) and the idom map
/// require. `None` when a terminator names a block the function does not
/// carry — a malformed image, which fails closed.
fn rebuild_cfg(func: &PcssaFunction) -> Option<Cfg> {
    let n = func
        .blocks
        .keys()
        .chain(func.terminators.keys())
        .map(|b| b.0 as usize + 1)
        .max()
        .unwrap_or(0);
    let mut cfg = Cfg::new();
    for _ in 0..n {
        cfg.add_block();
    }
    for (&b, term) in &func.terminators {
        for succ in terminator_successors(term) {
            cfg.add_edge(b, succ, EdgeKind::Normal, EdgeOrigin::BlockExit)
                .ok()?;
        }
    }
    Some(cfg)
}

/// Instruction → the block that contains it.
fn inst_blocks(func: &PcssaFunction) -> HashMap<InstId, BlockId> {
    let mut out = HashMap::new();
    for (&b, insts) in &func.blocks {
        for &i in insts {
            out.insert(i, b);
        }
    }
    out
}

/// Value → its defining instruction (instruction-defined values only).
fn value_insts(func: &PcssaFunction) -> HashMap<ValueId, InstId> {
    let mut out = HashMap::new();
    for (&v, d) in &func.value_defs {
        if let ValueDefinition::Instruction(i) = d {
            out.insert(v, *i);
        }
    }
    out
}

/// Value → the block where it is defined.
///
/// Non-instruction definitions (parameters, constants, entry and internal
/// definitions) are available at function entry and dominate everything
/// (pc_ssa.md CORRECTION C).
fn value_blocks(func: &PcssaFunction) -> HashMap<ValueId, BlockId> {
    let ib = inst_blocks(func);
    let mut out = HashMap::new();
    for (&v, d) in &func.value_defs {
        let b = match d {
            ValueDefinition::Instruction(i) => ib.get(i).copied(),
            _ => Some(func.entry),
        };
        if let Some(b) = b {
            out.insert(v, b);
        }
    }
    out
}

// ---- the independent fact gate ----

/// The re-derivation context for one function's facts.
///
/// Holds only what is read off the function image and the caller's effect
/// map — nothing from the producer's claims. Both the planner and the
/// independent checker run their own checks through it (F3: the checker must
/// not call the planner).
struct FactGate<'a> {
    func: &'a PcssaFunction,
    validity: ValidityChecker,
}

impl<'a> FactGate<'a> {
    /// Build the gate, or `None` when the image cannot support one — the
    /// caller then establishes nothing (fail closed).
    fn new(
        func: &'a PcssaFunction,
        effects: &'a HashMap<InstId, EffectSummary>,
        world_matched: bool,
    ) -> Option<Self> {
        // `compute_dominators` hardcodes entry = `BlockId(0)`; any other
        // entry would make the idom map meaningless, so the gate refuses.
        if func.entry != BlockId(0) {
            return None;
        }
        let cfg = rebuild_cfg(func)?;
        let mut validity = ValidityChecker::new();
        validity.dominators = DominatorTree::from_cfg(&cfg);
        validity.effects = effects.clone();
        validity.inst_blocks = inst_blocks(func);
        validity.value_blocks = value_blocks(func);
        validity.value_insts = value_insts(func);
        if world_matched {
            validity.clear_world_deps();
        }
        validity.set_runtime_preconditions(BTreeSet::new());
        Some(Self { func, validity })
    }

    /// Step 1: the per-family witness checker re-derives the claim from the
    /// witness alone, re-reading the op from the IR.
    fn witness(&self, fact: &Fact) -> Result<(), String> {
        let ctx = WitnessContext::new(
            self.func,
            &self.validity.effects,
            &self.validity.dominators,
        );
        check_fact(fact, &ctx).map_err(|e| format!("witness rejected: {e}"))
    }

    /// Step 2: the validity checker re-derives that the fact is valid at its
    /// natural use point — dominance, effect preservation, world dependency
    /// (F6) and GC safety.
    ///
    /// `runtime_preconditions` is cleared deliberately, and only here: that
    /// set is the *generic* path's rule ("a `NonNull`/`InBounds` claim needs
    /// a runtime guard unless discharged"). Every consumer of this gate is a
    /// proof-gated native decision that discharges it in its own way — a
    /// property recipe emits the `NonNull` guard itself, and the T1 package
    /// requires the strictly stronger proof set (`NoByteOffsetOverflow`,
    /// `GcPin`, `StableBacking`, non-negative range) that
    /// `crate::verify::dps` re-derives independently. Nothing else is
    /// skipped: the witness check, dominance, effect conflict, world
    /// dependency and GC safety all still run.
    fn valid(&self, fact: &Fact) -> Result<(), String> {
        self.validity.check_all(std::slice::from_ref(fact))
            .map(|()| ())
            .map_err(|errs| {
                let msgs: Vec<String> = errs.iter().map(|e| e.to_string()).collect();
                format!("not valid at its use point: {}", msgs.join("; "))
            })
    }

    /// Establish one produced fact: witness, then validity. Both fail closed.
    fn establish(&self, p: &ProducedFact) -> Result<(), String> {
        self.witness(&p.fact)?;
        self.valid(&p.fact)
    }
}

// ---- grammar ↔ T1 projection ----

/// The realm-stable identity a shape-family grammar fact projects through.
///
/// `Fact::ShapeFact` and `Fact::PrototypeFact` carry the identity the producer
/// published beside them — [`RealmStableIdentities::for_fact`] matches the
/// exact `(value, local shape id)` pair, so an identity recorded for a
/// *different* shape of the same value is not this fact's identity.
///
/// `Fact::OwnDataProperty` names no shape, so its identity is the one
/// published beside the `ShapeFact` for the same value: "this value has this
/// own data property" is a claim about that value's shape, and it is the only
/// realm-stable content the run published for it. With no published shape
/// identity there is no realm-stable content at all, and the answer is `None`
/// — never [`ShapeContentHash::ZERO`], which is the reserved no-identity
/// marker rather than a digest.
fn shape_family_identity(f: &Fact, ids: &RealmStableIdentities) -> Option<ShapeContentHash> {
    let digest = match f {
        Fact::ShapeFact(..) | Fact::PrototypeFact(..) => match ids.for_fact(f)? {
            RealmStableIdentity::Shape(s) => s.content,
            RealmStableIdentity::ProtoChain(c) => c.content,
        },
        Fact::OwnDataProperty(v, _) => ids.shapes.get(v)?.content,
        _ => return None,
    };
    if digest.is_zero() {
        None
    } else {
        Some(digest)
    }
}

/// Project an established grammar fact onto the T1 witness vocabulary.
///
/// The six numeric families with an exact 1:1 mirror are projected as they
/// always were. The three shape families are projected **through the
/// realm-stable content hash** the producer published beside them (F6/C3):
/// the process-local `ShapeId` the grammar payload carries never crosses this
/// boundary, because a registry index means nothing outside the process that
/// built the registry.
///
/// The T1-only families (`GcPin`, `TypedArrayKind`, `NoByteOffsetOverflow`,
/// `LoopPollSafepoint`) have no grammar variant, so a producer can never
/// supply them — a raw typed-memory access therefore still needs them from
/// the caller's input, exactly as before. Nothing is invented: a family with
/// no mirror, or a shape fact with no published identity, is simply not
/// projected, which can only make the plan more conservative, never less.
///
/// A projected shape fact is a **proof input only**. No T1 transform is
/// licensed by one, so projecting it can never turn a helper call into a
/// direct lowering (F3) — it only lets a plan *cite* the shape evidence it
/// consumed.
fn project_to_t1(f: &Fact, ids: &RealmStableIdentities) -> Option<T1Fact> {
    Some(match f {
        Fact::NonNull(v) => T1Fact::NonNull(*v),
        Fact::ExactInteger(v) => T1Fact::ExactInteger(*v),
        Fact::IntRange(v, lo, hi) => T1Fact::IntRange(*v, *lo, *hi),
        Fact::InBounds(v, lo, hi) => T1Fact::InBounds(*v, *lo, *hi),
        Fact::StableBacking(v) => T1Fact::StableBacking(*v),
        Fact::NoAlias(a, b) => T1Fact::NoAlias(*a, *b),
        Fact::ShapeFact(v, _) => T1Fact::ShapeFact(*v, shape_family_identity(f, ids)?),
        Fact::PrototypeFact(v, _) => T1Fact::PrototypeFact(*v, shape_family_identity(f, ids)?),
        Fact::OwnDataProperty(v, k) => T1Fact::OwnDataProperty(
            *v,
            T1PropertyKey::of(*k),
            shape_family_identity(f, ids)?,
        ),
        _ => return None,
    })
}

/// A deterministic description of a grammar fact, for `MissingFact` reasons.
fn describe_grammar_fact(f: &Fact) -> String {
    format!("{f:?}")
}

// ---- the property-site rule ----

/// The guards a direct-offset property access still needs, in canonical
/// order, given the facts established for `receiver` at static `key`.
///
/// The comparison happens at the *grammar* level, exactly as
/// `ic::guard_recipes::PropertyGuardRecipe::missing_facts` documents:
/// `OwnDataProperty` and `StableDescriptor` project onto the same
/// `Fact::OwnDataProperty`, so a producer that proved the own-data-property
/// fact has proven both guards' dependency. `NoUnknownCall` is absent by
/// design — it is a *region* property discharged by the emitted
/// `GuardNoReentry`, not something a producer proves.
fn missing_property_guards(
    receiver: ValueId,
    key: PropertyKey,
    established: &HashSet<Fact>,
) -> Vec<PropertyGuardKind> {
    let has = |pred: &dyn Fn(&Fact) -> bool| established.iter().any(|f| pred(f));
    let own_data = has(&|f| matches!(f, Fact::OwnDataProperty(v, k) if *v == receiver && *k == key));
    let shape = has(&|f| matches!(f, Fact::ShapeFact(v, _) if *v == receiver));
    let proto = has(&|f| matches!(f, Fact::PrototypeFact(v, _) if *v == receiver));
    let non_null = has(&|f| matches!(f, Fact::NonNull(v) if *v == receiver));
    let mut missing = Vec::new();
    for kind in REQUIRED_DIRECT_GUARDS {
        let covered = match kind {
            PropertyGuardKind::NonNull => non_null,
            PropertyGuardKind::ExactShape => shape,
            PropertyGuardKind::OwnDataProperty => own_data,
            PropertyGuardKind::StableDescriptor => own_data,
            PropertyGuardKind::PrototypeDeps => proto,
            // Discharged by the emitted guard, never by a producer.
            PropertyGuardKind::NoUnknownCall => true,
        };
        if !covered {
            missing.push(*kind);
        }
    }
    missing
}

/// The effect summary of a direct-offset access: a pure field read, plus the
/// field write for a store. Mirrors `opt::t2_property::apply_t2` exactly, so
/// the `dropped` claim the side plan makes is the same claim the T2 pass
/// makes.
fn direct_offset_effects(base: ValueId, offset: usize, store: bool) -> EffectSummary {
    let field = Location::Field(base, offset as u32);
    let mut after = EffectSummary::pure();
    after.reads.insert(field);
    if store {
        after.writes.insert(field);
    }
    after
}

/// The conservative "no effect information" summary: every may_* flag set,
/// reads/writes top. Mirrors `ir::facts::validity::unknown_effect` — a
/// missing entry fails closed rather than being treated as pure.
fn unknown_effect() -> EffectSummary {
    let mut e = EffectSummary::pure();
    e.reads = crate::ir::pcssa::effects::LocationSet::top();
    e.writes = crate::ir::pcssa::effects::LocationSet::top();
    e.may_call_user_code = true;
    e.may_call_host = true;
    e.may_reenter = true;
    e.may_throw = true;
    e.may_allocate = true;
    e.may_safepoint = true;
    e.may_suspend = true;
    e.may_access_shared_memory = true;
    e
}

// ---- the planner ----

/// Plan the whole admitted program, driven by the established facts.
///
/// Returns the main plan and the fact side plan. The main plan is planned
/// from `working_facts(input) ∪ (the projection of the established facts)`,
/// so an op whose witnesses the producers established is planned `Direct`
/// here and a helper call by [`plan_dps`] — that delta is the measured
/// benefit of the fact producers, and [`verify_dps_facts`] re-derives it.
///
/// Deterministic: functions are visited in `FuncId` order, sites in
/// instruction-id order, and fact ids are sorted before they are recorded.
pub fn plan_dps_with_facts(
    input: &DpsInput,
    facts: &DpsFactInput,
    policy: &DpsPolicy,
) -> (DpsPlan, DpsFactPlan) {
    let world_matched = matches!(
        match_world(facts.world_policy, facts.world_state),
        WorldMatch::Match
    );

    let mut func_ids: Vec<FuncId> = input.functions.keys().copied().collect();
    func_ids.sort_by_key(|f| f.0);

    // Pass A: establish the fact basis, per function. A function with no
    // fact input, or whose image cannot support a gate, establishes nothing
    // — its basis is exactly its input fact set, so its main-plan entries are
    // byte-identical to `plan_dps`'s.
    let mut established: BTreeMap<FuncId, Vec<PlanFact>> = BTreeMap::new();
    let mut basis: BTreeMap<FuncId, HashSet<T1Fact>> = BTreeMap::new();
    let mut gate_available: BTreeMap<FuncId, bool> = BTreeMap::new();
    for fid in &func_ids {
        let src = &input.functions[fid];
        let mut est: Vec<PlanFact> = Vec::new();
        let gate = facts
            .functions
            .get(fid)
            .and_then(|ff| FactGate::new(ff.func, &src.effects, world_matched));
        gate_available.insert(*fid, gate.is_some());
        if let (Some(ff), Some(gate)) = (facts.functions.get(fid), gate.as_ref()) {
            for p in &ff.produced {
                if gate.establish(p).is_ok() {
                    est.push(PlanFact {
                        id: p.id,
                        fact: p.fact.clone(),
                        witness: PlanWitness::from_fact_witness(&p.witness),
                    });
                }
            }
            est.sort_by_key(|p| p.id.0);
        }
        let mut b = working_facts(&src.facts);
        // The identities the same producer run published. A function with no
        // fact input establishes nothing, so its basis is exactly its input
        // fact set either way.
        let identities = facts
            .functions
            .get(fid)
            .map(|ff| ff.identities.clone())
            .unwrap_or_default();
        for p in &est {
            if let Some(t) = project_to_t1(&p.fact, &identities) {
                b.insert(t);
            }
        }
        established.insert(*fid, est);
        basis.insert(*fid, b);
    }

    // Pass B: the main plan, on the augmented basis. `plan_dps` is the
    // unchanged three-pass algorithm; only the fact set it reads differs.
    let mut augmented: BTreeMap<FuncId, DpsFunctionInput> = input.functions.clone();
    for (fid, b) in &basis {
        if let Some(f) = augmented.get_mut(fid) {
            f.facts = b.clone();
        }
    }
    let aug_input = DpsInput {
        functions: &augmented,
        world_state: input.world_state,
        summaries: input.summaries,
    };
    let plan = plan_dps(&aug_input, policy);

    // Pass C: the fact side plan.
    let mut functions: BTreeMap<FuncId, FunctionFactPlan> = BTreeMap::new();
    for fid in &func_ids {
        let src = &input.functions[fid];
        let est = &established[fid];
        let gate_ok = facts
            .functions
            .get(fid)
            .map(|ff| FactGate::new(ff.func, &src.effects, world_matched).is_some())
            .unwrap_or(false);

        let mut sites: Vec<FactSitePlan> = Vec::new();
        if let Some(ff) = facts.functions.get(fid) {
            let mut props: Vec<&DpsPropertySite> = ff.property_sites.iter().collect();
            props.sort_by_key(|s| s.inst.0);
            for s in props {
                sites.push(plan_property_site(s, est, &src.effects, gate_ok));
            }
            let mut calls: Vec<&DpsCallSite> = ff.call_sites.iter().collect();
            calls.sort_by_key(|s| s.inst.0);
            for s in calls {
                sites.push(plan_call_site(
                    s,
                    est,
                    &src.effects,
                    input.summaries,
                    gate_ok,
                ));
            }
            sites.sort_by_key(|s| s.inst.0);
        }

        let direct_sites = sites
            .iter()
            .filter(|s| s.choice == FactOpChoice::Direct)
            .count() as u32;
        let helper_sites = sites.len() as u32 - direct_sites;

        // The delta the established facts contributed, as plain data. Every
        // projected variant mirrors exactly, so this round-trips.
        let base = working_facts(&src.facts);
        let identities = facts
            .functions
            .get(fid)
            .map(|ff| ff.identities.clone())
            .unwrap_or_default();
        let mut added: Vec<T1Fact> = est
            .iter()
            .filter_map(|p| project_to_t1(&p.fact, &identities))
            .filter(|t| !base.contains(t))
            .collect();
        added.sort();
        let t1_added: Vec<FactRef> = added.iter().filter_map(FactRef::from_t1_fact).collect();

        functions.insert(
            *fid,
            FunctionFactPlan {
                func_id: *fid,
                sites,
                established: est.clone(),
                t1_added,
                direct_sites,
                helper_sites,
            },
        );
    }

    let mut fact_plan = DpsFactPlan {
        version: DPS_FACT_PLAN_VERSION,
        functions,
        fact_hash: [0u8; 32],
    };
    fact_plan.fact_hash = compute_fact_hash(&fact_plan);
    (plan, fact_plan)
}

// ---- the site rules ----

/// The ids of the established facts a site may rely on, in `FactId` order.
///
/// Only facts whose subject is one of `subjects` are named: a proof-package
/// reference must be exactly the evidence the decision consumed, never a
/// wider set that happens to be established.
fn relevant_fact_ids(established: &[PlanFact], subjects: &[ValueId]) -> Vec<FactId> {
    let mut out: Vec<FactId> = established
        .iter()
        .filter(|p| {
            p.fact
                .subject_values()
                .iter()
                .any(|v| subjects.contains(v))
        })
        .map(|p| p.id)
        .collect();
    out.sort_by_key(|i| i.0);
    out.dedup();
    out
}

/// Plan one property site.
///
/// A site is `Direct` only when every guard the C2 recipe requires is
/// discharged — either by an established fact or (for `NoUnknownCall`, a
/// region property) by the emitted guard itself. The comparison happens at
/// the grammar level, exactly as
/// `ic::guard_recipes::PropertyGuardRecipe::missing_facts` documents: a
/// producer that proved `Fact::OwnDataProperty` has proven both the
/// `OwnDataProperty` and the `StableDescriptor` guard's dependency.
fn plan_property_site(
    site: &DpsPropertySite,
    established: &[PlanFact],
    effects: &HashMap<InstId, EffectSummary>,
    gate_ok: bool,
) -> FactSitePlan {
    let kind = match site.kind {
        T2SiteKind::Load => FactSiteKind::PropertyLoad,
        T2SiteKind::Store => FactSiteKind::PropertyStore,
    };
    let helper = |reason: FactDecisionReason| FactSitePlan {
        inst: site.inst,
        kind,
        choice: FactOpChoice::HelperCall,
        reason,
        facts: Vec::new(),
        dropped: Vec::new(),
    };

    // A guarded-only rewrite stands on its runtime guards alone: there is no
    // static proof to name, so it stays a helper call. The same holds for a
    // site with no resolved offset — a dynamic key can never pin a
    // descriptor, and an offset-less terminal is not a direct lowering.
    if site.facts.is_empty() || site.offset.is_none() {
        return helper(FactDecisionReason::NoStaticProof);
    }
    if !gate_ok {
        return helper(FactDecisionReason::GateUnavailable(
            "function image cannot support fact re-derivation".to_string(),
        ));
    }

    let est_set: HashSet<Fact> = established.iter().map(|p| p.fact.clone()).collect();
    if let Some(first) = missing_property_guards(site.receiver, site.key, &est_set).first() {
        return helper(FactDecisionReason::MissingFact(first.name().to_string()));
    }

    let offset = site.offset.unwrap_or_default();
    let after = direct_offset_effects(site.receiver, offset, site.kind == T2SiteKind::Store);
    let dropped = match effects.get(&site.inst) {
        Some(before) => dropped_fields(before, &after),
        // No registered effect summary: the image is incomplete, so nothing
        // is claimed — fail closed, exactly as `plan_ops` does.
        None => Vec::new(),
    };
    FactSitePlan {
        inst: site.inst,
        kind,
        choice: FactOpChoice::Direct,
        reason: FactDecisionReason::FactsComplete,
        facts: relevant_fact_ids(established, &[site.receiver]),
        dropped,
    }
}

/// Plan one call site.
///
/// A site is `Direct` only when an established `Fact::CallTarget` names the
/// target, the target's own summary passes `check_callee_contract` (F3: an
/// under-declared summary would let the direct call drop an effect the
/// callee actually has), and the world matched — `CallTarget` is a
/// world-dependency family, so without a match it establishes nothing.
fn plan_call_site(
    site: &DpsCallSite,
    established: &[PlanFact],
    effects: &HashMap<InstId, EffectSummary>,
    summaries: &DependencyGraph,
    gate_ok: bool,
) -> FactSitePlan {
    let helper = |reason: FactDecisionReason| FactSitePlan {
        inst: site.inst,
        kind: FactSiteKind::Call,
        choice: FactOpChoice::HelperCall,
        reason,
        facts: Vec::new(),
        dropped: Vec::new(),
    };

    if site.target.is_none() || site.facts.is_empty() {
        return helper(FactDecisionReason::NoStaticProof);
    }
    if !gate_ok {
        return helper(FactDecisionReason::GateUnavailable(
            "function image cannot support fact re-derivation".to_string(),
        ));
    }
    let target = site.target.unwrap_or(FuncId(0));

    // The proven target must be the site's callee value, and the fact must
    // be one this function actually established.
    let proven = established.iter().any(|p| {
        matches!(&p.fact, Fact::CallTarget(v, t) if *v == site.callee && *t == target)
    });
    if !proven {
        return helper(FactDecisionReason::MissingFact(format!(
            "CallTarget(v{}, func {})",
            site.callee.0, target.0
        )));
    }

    let Some(summary) = summaries.nodes.get(&target) else {
        return helper(FactDecisionReason::MissingFact(format!(
            "no summary for func {}",
            target.0
        )));
    };
    if let Err(e) = check_callee_contract(summary) {
        return helper(FactDecisionReason::CalleeContract(format!("{e:?}")));
    }

    let after = refined_call_effects(&summary.effects);
    let dropped = match effects.get(&site.inst) {
        Some(before) => dropped_fields(before, &after),
        None => Vec::new(),
    };
    FactSitePlan {
        inst: site.inst,
        kind: FactSiteKind::Call,
        choice: FactOpChoice::Direct,
        reason: FactDecisionReason::FactsComplete,
        facts: relevant_fact_ids(established, &[site.callee]),
        dropped,
    }
}

// ---- the side-plan hash and manifest ----

/// Content hash over every field of the fact side plan except `fact_hash`.
///
/// Domain-separated from the main plan's `b"jx-dps-plan-v1"` so the two
/// artifacts can never be confused, and computed the same way (blake3 over
/// bincode with the hash field zeroed).
pub fn compute_fact_hash(plan: &DpsFactPlan) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(FACT_HASH_DOMAIN);
    hasher.update(
        &bincode::serialize(&DpsFactPlan {
            version: plan.version,
            functions: plan.functions.clone(),
            fact_hash: [0u8; 32],
        })
        .unwrap_or_default(),
    );
    hasher.finalize().into()
}

impl DpsFactPlan {
    /// Serialize the side plan to its canonical bincode form.
    pub fn to_bytes(&self) -> Vec<u8> {
        bincode::serialize(self).unwrap_or_default()
    }

    /// Decode a side plan. Does NOT verify `fact_hash` — callers compare
    /// against [`compute_fact_hash`].
    pub fn from_bytes(bytes: &[u8]) -> Option<DpsFactPlan> {
        bincode::deserialize(bytes).ok()
    }

    /// The manifest entry `(name, bytes)` for this side plan (C3 `Metadata`).
    pub fn manifest_entry(&self) -> (String, Vec<u8>) {
        (DPS_FACT_MANIFEST_ENTRY_NAME.to_string(), self.to_bytes())
    }

    /// Content hash of the serialized side plan, for the manifest entry hash.
    pub fn manifest_hash(&self) -> [u8; 32] {
        *blake3::hash(&self.to_bytes()).as_bytes()
    }

    /// The side-plan entry for `func`, if any.
    pub fn function(&self, func_id: FuncId) -> Option<&FunctionFactPlan> {
        self.functions.get(&func_id)
    }

    /// Aggregate counts.
    pub fn stats(&self) -> DpsFactStats {
        let mut s = DpsFactStats::default();
        for f in self.functions.values() {
            if !f.established.is_empty() {
                s.functions_with_facts += 1;
            }
            s.direct_sites += f.direct_sites;
            s.helper_sites += f.helper_sites;
            s.established_facts += f.established.len() as u32;
        }
        s
    }
}

// ---- the independent checker (finding F3) ----

/// Why the independent checker rejected a fact side plan.
///
/// Every variant names the exact field that failed, so a rejection is
/// actionable rather than a bare "invalid".
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DpsFactVerifyError {
    /// The side plan was produced by a different format version.
    VersionMismatch { found: u32, expected: u32 },
    /// `fact_hash` does not cover the side plan's contents (tampering).
    HashMismatch,
    /// The side plan covers a different function set than the main input.
    FunctionSetMismatch,
    /// A produced fact failed independent re-witnessing.
    WitnessRejected { func: FuncId, fact: String, why: String },
    /// A produced fact is not valid at its use point (dominance, effects,
    /// world dependency, GC).
    ValidityRejected { func: FuncId, fact: String, why: String },
    /// The function image cannot support re-derivation, but the plan claims
    /// fact-driven decisions for it.
    GateUnavailable { func: FuncId },
    /// The world did not match, so world-dependency families establish
    /// nothing — yet the plan relies on one.
    WorldMismatch { func: FuncId },
    /// A site entry does not match an independent re-derivation.
    DecisionMismatch {
        func: FuncId,
        inst: InstId,
        planned: String,
        derived: String,
    },
    /// A site entry's `dropped` claim does not match the re-derivation.
    DroppedMismatch {
        func: FuncId,
        inst: InstId,
        planned: Vec<String>,
        derived: Vec<String>,
    },
    /// A site's cited facts are not the exact independently derived evidence
    /// set. Ordering is ignored, but omissions, substitutions and duplicates
    /// are rejected.
    FactRefsMismatch {
        func: FuncId,
        inst: InstId,
        planned: Vec<FactId>,
        derived: Vec<FactId>,
    },
    /// A site entry names fact ids that are not established for it.
    UnknownFactRef { func: FuncId, inst: InstId },
    /// The recorded `t1_added` delta does not match the re-derivation.
    T1DeltaMismatch { func: FuncId },
    /// The recorded per-function counts do not match the site entries.
    CountMismatch { func: FuncId },
    /// The main plan is not admitted by the existing independent verifier.
    MainPlanRejected(crate::verify::dps::DpsVerifyError),
}

impl fmt::Display for DpsFactVerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DpsFactVerifyError::VersionMismatch { found, expected } => write!(
                f,
                "fact plan version {found} != expected {expected}"
            ),
            DpsFactVerifyError::HashMismatch => write!(f, "fact_hash does not cover the plan"),
            DpsFactVerifyError::FunctionSetMismatch => {
                write!(f, "fact plan covers a different function set")
            }
            DpsFactVerifyError::WitnessRejected { func, fact, why } => write!(
                f,
                "func {}: fact {fact} failed re-witnessing: {why}",
                func.0
            ),
            DpsFactVerifyError::ValidityRejected { func, fact, why } => write!(
                f,
                "func {}: fact {fact} is not valid at its use point: {why}",
                func.0
            ),
            DpsFactVerifyError::GateUnavailable { func } => write!(
                f,
                "func {}: image cannot support fact re-derivation",
                func.0
            ),
            DpsFactVerifyError::WorldMismatch { func } => write!(
                f,
                "func {}: world did not match, so no world-dependency fact is established",
                func.0
            ),
            DpsFactVerifyError::DecisionMismatch {
                func,
                inst,
                planned,
                derived,
            } => write!(
                f,
                "func {} inst {}: planned {planned}, independently derived {derived}",
                func.0, inst.0
            ),
            DpsFactVerifyError::DroppedMismatch {
                func,
                inst,
                planned,
                derived,
            } => write!(
                f,
                "func {} inst {}: planned dropped {planned:?}, derived {derived:?}",
                func.0, inst.0
            ),
            DpsFactVerifyError::FactRefsMismatch {
                func,
                inst,
                planned,
                derived,
            } => write!(
                f,
                "func {} inst {}: cited facts {planned:?} differ from derived evidence {derived:?}",
                func.0, inst.0
            ),
            DpsFactVerifyError::UnknownFactRef { func, inst } => write!(
                f,
                "func {} inst {}: names a fact id that is not established",
                func.0, inst.0
            ),
            DpsFactVerifyError::T1DeltaMismatch { func } => {
                write!(f, "func {}: t1_added delta mismatch", func.0)
            }
            DpsFactVerifyError::CountMismatch { func } => {
                write!(f, "func {}: site counts mismatch", func.0)
            }
            DpsFactVerifyError::MainPlanRejected(e) => {
                write!(f, "main plan rejected by the DPS verifier: {e}")
            }
        }
    }
}

impl std::error::Error for DpsFactVerifyError {}

/// Independently verify a fact side plan (BASELINE finding F3).
///
/// This is the checker, not the planner: it re-derives every decision from
/// the same inputs and never calls back into [`plan_dps_with_facts`]. It
///
/// 1. re-computes `fact_hash`,
/// 2. re-witnesses every produced fact through the landed per-family
///    checkers (`ir::facts::witness::check_fact`) and re-checks validity
///    through `ir::facts::validity::ValidityChecker`,
/// 3. re-derives every site decision and every `dropped` claim,
/// 4. re-derives the `t1_added` delta and the per-function counts, and
/// 5. hands the main plan to the existing `crate::verify::dps` checker on a
///    input augmented with the side plan's published basis, so the main plan
///    is checked exactly as it always was.
///
/// A tampered fact, witness, summary or decision is rejected; a missing fact
/// degrades to a helper call, which is the current behaviour and therefore
/// always admitted.
pub fn verify_dps_facts(
    plan: &DpsPlan,
    fact_plan: &DpsFactPlan,
    input: &DpsInput,
    facts: &DpsFactInput,
    policy: &DpsPolicy,
) -> Result<DpsFactStats, DpsFactVerifyError> {
    // (1) version + content hash.
    if fact_plan.version != DPS_FACT_PLAN_VERSION {
        return Err(DpsFactVerifyError::VersionMismatch {
            found: fact_plan.version,
            expected: DPS_FACT_PLAN_VERSION,
        });
    }
    if fact_plan.fact_hash != compute_fact_hash(fact_plan) {
        return Err(DpsFactVerifyError::HashMismatch);
    }
    if fact_plan.functions.len() != input.functions.len() {
        return Err(DpsFactVerifyError::FunctionSetMismatch);
    }

    let world_matched = matches!(
        match_world(facts.world_policy, facts.world_state),
        WorldMatch::Match
    );

    let mut func_ids: Vec<FuncId> = input.functions.keys().copied().collect();
    func_ids.sort_by_key(|f| f.0);

    // The basis the main plan must have been planned from, rebuilt here from
    // the side plan's own record of the established facts.
    let mut augmented: BTreeMap<FuncId, DpsFunctionInput> = input.functions.clone();

    for fid in &func_ids {
        let src = &input.functions[fid];
        let fp = fact_plan
            .functions
            .get(fid)
            .ok_or(DpsFactVerifyError::FunctionSetMismatch)?;

        // (2) re-witness + re-validate every established fact.
        let gate = facts
            .functions
            .get(fid)
            .and_then(|ff| FactGate::new(ff.func, &src.effects, world_matched));
        let mut est_set: HashSet<Fact> = HashSet::new();
        for p in &fp.established {
            let Some(gate) = gate.as_ref() else {
                return Err(DpsFactVerifyError::GateUnavailable { func: *fid });
            };
            gate.witness(&p.fact)
                .map_err(|why| DpsFactVerifyError::WitnessRejected {
                    func: *fid,
                    fact: describe_grammar_fact(&p.fact),
                    why,
                })?;
            gate.valid(&p.fact)
                .map_err(|why| DpsFactVerifyError::ValidityRejected {
                    func: *fid,
                    fact: describe_grammar_fact(&p.fact),
                    why,
                })?;
            est_set.insert(p.fact.clone());
        }

        // The established set must be exactly what the producers' claims
        // reduce to under the same gate — no more (an unproven fact is
        // recorded) and no less (a proven fact is dropped to weaken a
        // decision's evidence).
        let expected: HashSet<Fact> = facts
            .functions
            .get(fid)
            .map(|ff| {
                ff.produced
                    .iter()
                    .filter(|p| {
                        gate.as_ref()
                            .map(|g| g.establish(p).is_ok())
                            .unwrap_or(false)
                    })
                    .map(|p| p.fact.clone())
                    .collect()
            })
            .unwrap_or_default();
        if est_set != expected {
            return Err(DpsFactVerifyError::WitnessRejected {
                func: *fid,
                fact: "<established set>".to_string(),
                why: "recorded set differs from the independently re-derived set".to_string(),
            });
        }

        // (3) re-derive every site decision.
        let gate_ok = gate.is_some();
        let ff = facts.functions.get(fid);
        let est_list: Vec<PlanFact> = fp.established.clone();

        let mut derived: Vec<FactSitePlan> = Vec::new();
        if let Some(ff) = ff {
            let mut props: Vec<&DpsPropertySite> = ff.property_sites.iter().collect();
            props.sort_by_key(|s| s.inst.0);
            for s in props {
                derived.push(plan_property_site(s, &est_list, &src.effects, gate_ok));
            }
            let mut calls: Vec<&DpsCallSite> = ff.call_sites.iter().collect();
            calls.sort_by_key(|s| s.inst.0);
            for s in calls {
                derived.push(plan_call_site(
                    s,
                    &est_list,
                    &src.effects,
                    input.summaries,
                    gate_ok,
                ));
            }
            derived.sort_by_key(|s| s.inst.0);
        }

        if derived.len() != fp.sites.len() {
            return Err(DpsFactVerifyError::CountMismatch { func: *fid });
        }
        for (want, got) in derived.iter().zip(fp.sites.iter()) {
            if want.inst != got.inst || want.kind != got.kind {
                return Err(DpsFactVerifyError::DecisionMismatch {
                    func: *fid,
                    inst: got.inst,
                    planned: format!("{:?}/{:?}", got.kind, got.choice),
                    derived: format!("{:?}/{:?}", want.kind, want.choice),
                });
            }
            if want.choice != got.choice {
                return Err(DpsFactVerifyError::DecisionMismatch {
                    func: *fid,
                    inst: got.inst,
                    planned: format!("{:?} ({:?})", got.choice, got.reason),
                    derived: format!("{:?} ({:?})", want.choice, want.reason),
                });
            }
            if want.dropped != got.dropped {
                return Err(DpsFactVerifyError::DroppedMismatch {
                    func: *fid,
                    inst: got.inst,
                    planned: got.dropped.clone(),
                    derived: want.dropped.clone(),
                });
            }
            // A direct entry may only name facts that are established.
            let known: HashSet<FactId> = fp.established.iter().map(|p| p.id).collect();
            for id in &got.facts {
                if !known.contains(id) {
                    return Err(DpsFactVerifyError::UnknownFactRef {
                        func: *fid,
                        inst: got.inst,
                    });
                }
            }
            // A merely established id is not necessarily evidence for this
            // site. Re-derive the exact citation set from the decision, while
            // treating list order as semantically irrelevant. Duplicate ids
            // are rejected rather than silently collapsed.
            let mut planned_fact_ids = got.facts.clone();
            planned_fact_ids.sort_by_key(|id| id.0);
            let duplicate_fact_id = planned_fact_ids
                .windows(2)
                .any(|pair| pair[0] == pair[1]);
            let mut derived_fact_ids = want.facts.clone();
            derived_fact_ids.sort_by_key(|id| id.0);
            if duplicate_fact_id || planned_fact_ids != derived_fact_ids {
                return Err(DpsFactVerifyError::FactRefsMismatch {
                    func: *fid,
                    inst: got.inst,
                    planned: got.facts.clone(),
                    derived: want.facts.clone(),
                });
            }
        }

        // (4) the t1 delta and the counts.
        let base = working_facts(&src.facts);
        // The same identities the planner projected through. A function with
        // no fact input establishes nothing, so its delta is empty either way.
        let identities = ff.map(|f| f.identities.clone()).unwrap_or_default();
        let mut want_added: Vec<T1Fact> = fp
            .established
            .iter()
            .filter_map(|p| project_to_t1(&p.fact, &identities))
            .filter(|t| !base.contains(t))
            .collect();
        want_added.sort();
        let want_refs: Vec<FactRef> = want_added
            .iter()
            .filter_map(FactRef::from_t1_fact)
            .collect();
        if want_refs != fp.t1_added {
            return Err(DpsFactVerifyError::T1DeltaMismatch { func: *fid });
        }
        let direct = fp
            .sites
            .iter()
            .filter(|s| s.choice == FactOpChoice::Direct)
            .count() as u32;
        if direct != fp.direct_sites || fp.sites.len() as u32 - direct != fp.helper_sites {
            return Err(DpsFactVerifyError::CountMismatch { func: *fid });
        }

        // Publish the basis the main plan was planned from.
        let mut b = base;
        for t in want_added {
            b.insert(t);
        }
        if let Some(f) = augmented.get_mut(fid) {
            f.facts = b;
        }
    }

    // (5) the main plan, on the published basis, through the existing
    // independent checker — unchanged, so it keeps checking exactly what it
    // always checked.
    let aug_input = DpsInput {
        functions: &augmented,
        world_state: input.world_state,
        summaries: input.summaries,
    };
    crate::verify::dps::verify_dps_plan(plan, &aug_input, policy)
        .map_err(DpsFactVerifyError::MainPlanRejected)?;

    Ok(fact_plan.stats())
}

// ---------------------------------------------------------------------------
// The cached-artifact path: a serialized SummaryPackage drives the plan
// ---------------------------------------------------------------------------

/// Why a summary package could not be loaded as DPS fact evidence.
///
/// Every variant is a refusal, never a warning: the caller declines the
/// package and falls back to freshly-produced facts (or the generic path). A
/// package's summaries are evidence only after the loader has confirmed, fail
/// closed, that they world-matched and their hashes verified (F6); anything
/// less establishes nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PackageFactError {
    /// A function the program plans has no summary in the package. A missing
    /// function is an error, never a hole the planner would silently admit.
    MissingFunction(FuncId),
    /// A record's self-hash does not verify: it was edited after it was made,
    /// so its canonical bytes are not the bytes its hash covers.
    TamperedRecord { func: FuncId },
    /// A record never recorded its world dependencies. Not admissible — the
    /// caller must decline rather than guess.
    WorldUnknown { func: FuncId },
    /// A record's declared world dependencies do not match the loading world
    /// (F6: a cross-world artifact licenses nothing).
    WorldRejected {
        func: FuncId,
        reason: WorldRejectReason,
    },
    /// A callee named by a used record has no record of its own, so the
    /// transitive hash cannot cover what it cannot see.
    MissingCallee { func: FuncId, callee: FuncId },
}

impl std::fmt::Display for PackageFactError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PackageFactError::MissingFunction(func) => {
                write!(f, "func {} has no summary in the package", func.0)
            }
            PackageFactError::TamperedRecord { func } => {
                write!(f, "summary for func {} fails its own hash", func.0)
            }
            PackageFactError::WorldUnknown { func } => {
                write!(f, "summary for func {} never recorded its world", func.0)
            }
            PackageFactError::WorldRejected { func, reason } => {
                write!(f, "summary for func {} does not match the world: {reason}", func.0)
            }
            PackageFactError::MissingCallee { func, callee } => write!(
                f,
                "callee {} of func {} has no summary in the package",
                callee.0, func.0
            ),
        }
    }
}

impl std::error::Error for PackageFactError {}

/// The defining instruction a package fact's witness names, grounded in the
/// image the fact is re-witnessed against.
///
/// The witness is a *record*, never the re-derivation: `check_fact` re-derives
/// every fact from the IR image, so this only has to be deterministic and
/// grounded. A value-subject fact names its subject's defining op; an
/// instruction-only fact (`MemoryDependenceFree`/`FPReassoc`) names the
/// instruction it carries. A subject with no defining instruction (a block
/// argument, say) falls back to the entry instruction — the fail-closed
/// direction, since the re-witnessing still runs and disposes of the claim.
fn package_fact_witness(fact: &Fact, func: &PcssaFunction) -> FactWitness {
    let inst = match fact {
        Fact::MemoryDependenceFree(inst) | Fact::FPReassoc(inst) => Some(*inst),
        _ => fact
            .subject_value()
            .and_then(|v| func.value_defs.get(&v))
            .and_then(|d| d.as_instruction()),
    };
    FactWitness::DefiningOp {
        inst: inst.unwrap_or(InstId(0)),
    }
}

/// Build the produced facts a package record carries, as the planner consumes
/// them.
///
/// Fact ids are the record's canonical (sorted) fact order, so the same
/// package always yields the same ids and the same plan — determinism the
/// artifact cache keys on. The package carries facts only; the realm-stable
/// identities and the property/call sites are producer-side and are *not* in
/// the package, so a shape fact loaded from a package is established but never
/// projected (no content digest to project through) — the fail-closed
/// direction, exactly as a producer that published no identity.
fn produced_facts_from_record(rec: &SummaryRecord, func: &PcssaFunction) -> Vec<ProducedFact> {
    rec.facts
        .iter()
        .enumerate()
        .map(|(i, fact)| ProducedFact {
            id: FactId(i as u64),
            fact: fact.clone(),
            witness: package_fact_witness(fact, func),
        })
        .collect()
}

/// Load the fact-side planner input for the program's functions from a
/// summary package — the cached artifact's per-function summaries.
///
/// This is the entry point that lets a cached artifact drive
/// [`plan_dps_with_facts`] *without re-analyzing*: the package already carries
/// the facts the producers established, so the producer pass is skipped and the
/// facts are read straight from the artifact. The `PcssaFunction` images still
/// come from the caller (the admitted program); the package supplies only the
/// facts, and the planner and the independent checker re-witness every one of
/// them against those images, so a package cannot make a claim the current IR
/// does not support.
///
/// Fail-closed, in this order, for every function the program plans:
///
/// 1. **Coverage** — the package must carry a record for it. A missing function
///    is an error, never a hole the planner would silently admit.
/// 2. **Self-hash** — the record's canonical bytes must hash to its recorded
///    `summary_hash`. A record edited after it was made proves nothing.
/// 3. **World** — the record's declared dependencies must match `world`
///    ([`match_summary_world`]). A cross-world or never-recorded artifact
///    licenses nothing (F6).
/// 4. **Closure** — the record's transitive hash must be computable, i.e. every
///    callee it names has a record of its own, so the hash covers the whole
///    call graph.
///
/// Only after all four does a function's facts become evidence.
pub fn load_package_fact_input<'a>(
    package: &SummaryPackage,
    images: &'a BTreeMap<FuncId, &'a PcssaFunction>,
    world: &LoadingWorld,
) -> Result<BTreeMap<FuncId, DpsFactFunctionInput<'a>>, PackageFactError> {
    let mut out: BTreeMap<FuncId, DpsFactFunctionInput<'a>> = BTreeMap::new();
    for (fid, image) in images {
        // (1) coverage: a missing function is an error, not a hole.
        let rec = package
            .record(*fid)
            .ok_or(PackageFactError::MissingFunction(*fid))?;
        // (2) self-hash: re-derive the record's hash from its canonical bytes.
        verify_summary_record(rec).map_err(|_| PackageFactError::TamperedRecord { func: *fid })?;
        // (3) world: a cross-world or unrecorded artifact establishes nothing.
        match match_summary_world(&rec.world, world) {
            WorldVerdict::Admissible => {}
            WorldVerdict::Unknown => {
                return Err(PackageFactError::WorldUnknown { func: *fid });
            }
            WorldVerdict::Reject(reason) => {
                return Err(PackageFactError::WorldRejected { func: *fid, reason });
            }
        }
        // (4) closure: the transitive hash must cover every callee.
        if let Err(TransitiveHashError::MissingSummary(callee)) = package.transitive_hash(*fid) {
            return Err(PackageFactError::MissingCallee {
                func: *fid,
                callee,
            });
        }
        out.insert(
            *fid,
            DpsFactFunctionInput {
                func_id: *fid,
                func: image,
                produced: produced_facts_from_record(rec, image),
                // The package carries facts only. Sites and identities are
                // producer-side; their absence is the fail-closed direction.
                property_sites: Vec::new(),
                call_sites: Vec::new(),
                identities: RealmStableIdentities::default(),
            },
        );
    }
    Ok(out)
}

/// Plan the whole program from a summary package: load the package's facts
/// (fail-closed on world/hash/closure), then run the unchanged fact-driven
/// planner over them.
///
/// This is [`plan_dps_with_facts`] with an *optional package input*: the
/// package's per-function summaries are the fact basis, and they are evidence
/// only because [`load_package_fact_input`] confirmed they world-matched and
/// their hashes verified. On any refusal the whole plan is refused — there is
/// no partial plan built from an unvalidated package.
///
/// The world the *planner* uses (`world_state`/`world_policy`) is the caller's,
/// exactly as for the freshly-analyzed path; the package's own world match is a
/// separate, loader-side gate over the artifact.
pub fn plan_dps_with_package<'a>(
    input: &DpsInput,
    package: &SummaryPackage,
    images: &'a BTreeMap<FuncId, &'a PcssaFunction>,
    world: &LoadingWorld,
    policy: &DpsPolicy,
) -> Result<(DpsPlan, DpsFactPlan), PackageFactError> {
    let fact_functions = load_package_fact_input(package, images, world)?;
    let facts = DpsFactInput {
        functions: &fact_functions,
        world_state: input.world_state,
        world_policy: &policy.world,
    };
    Ok(plan_dps_with_facts(input, &facts, policy))
}

/// Why the package-driven verification refused a plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PackageFactVerifyError {
    /// The package could not be loaded as fact evidence (world/hash/closure).
    Load(PackageFactError),
    /// The plan failed independent verification (finding F3).
    Verify(DpsFactVerifyError),
}

impl std::fmt::Display for PackageFactVerifyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PackageFactVerifyError::Load(e) => write!(f, "package refused: {e}"),
            PackageFactVerifyError::Verify(e) => write!(f, "plan rejected: {e}"),
        }
    }
}

impl std::error::Error for PackageFactVerifyError {}

/// Independently verify a fact side plan against a summary package.
///
/// This is [`verify_dps_facts`] with the fact basis **re-derived from the
/// package**, not taken from memory: the loader rebuilds the produced facts
/// from the package's records (re-hashing each record's canonical bytes and
/// re-matching its world), and the checker then re-witnesses every one of them
/// against the program's IR images. A caller therefore cannot hand the checker
/// an in-memory fact set that disagrees with the artifact — what is verified is
/// exactly what the package carries.
///
/// On any loader refusal the plan is refused whole: there is no verification of
/// a plan whose evidence came from an unvalidated package.
pub fn verify_dps_with_package<'a>(
    plan: &DpsPlan,
    fact_plan: &DpsFactPlan,
    input: &DpsInput,
    package: &SummaryPackage,
    images: &'a BTreeMap<FuncId, &'a PcssaFunction>,
    world: &LoadingWorld,
    policy: &DpsPolicy,
) -> Result<DpsFactStats, PackageFactVerifyError> {
    let fact_functions =
        load_package_fact_input(package, images, world).map_err(PackageFactVerifyError::Load)?;
    let facts = DpsFactInput {
        functions: &fact_functions,
        world_state: input.world_state,
        world_policy: &policy.world,
    };
    verify_dps_facts(plan, fact_plan, input, &facts, policy).map_err(PackageFactVerifyError::Verify)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fact_gate_cached_validity_matches_fresh_context_for_adversarial_facts() {
        let mut func = PcssaFunction::new(BlockId(0));
        func.blocks.insert(BlockId(0), Vec::new());
        func.terminators.insert(BlockId(0), Terminator::Return { value: None });
        let effects = HashMap::new();
        let cached = FactGate::new(&func, &effects, false).expect("valid one-block image");

        // Exercise both the matched and unmatched world paths, payload
        // rejection, and positional fail-closed behavior. A new gate per fact
        // models the former per-fact setup and must agree with the cached one.
        let facts = [
            Fact::NonNull(ValueId(7)),
            Fact::InBounds(ValueId(8), 0, 4),
            Fact::ShapeFact(ValueId(9), crate::ssa::braun::ShapeId(1)),
            Fact::MemoryDependenceFree(InstId(404)),
            Fact::Aligned(ValueId(10), 3),
        ];
        for world_matched in [false, true] {
            let cached = FactGate::new(&func, &effects, world_matched).unwrap();
            for fact in &facts {
                let fresh = FactGate::new(&func, &effects, world_matched).unwrap();
                assert_eq!(
                    cached.valid(fact),
                    fresh.valid(fact),
                    "cached validity diverged for {fact:?}, world_matched={world_matched}"
                );
            }
        }
    }
    use crate::ir::pcssa::effects::{Location, LocationSet};
    use crate::ir::pcssa::ops::PcConst;

    fn vid(n: u32) -> ValueId {
        ValueId(n)
    }
    fn iid(n: u32) -> InstId {
        InstId(n)
    }

    fn world_state() -> WorldState {
        WorldState {
            version: 1,
            world_hash: [7u8; 32],
            mutations: BTreeSet::new(),
        }
    }

    fn full_facts() -> HashSet<T1Fact> {
        [
            T1Fact::NonNull(vid(1)),
            T1Fact::TypedArrayKind(vid(1), "Float64Array"),
            T1Fact::StableBacking(vid(1)),
            T1Fact::GcPin(vid(1)),
            T1Fact::ExactInteger(vid(2)),
            T1Fact::IntRange(vid(2), 0, 99),
            T1Fact::InBounds(vid(2), 0, 99),
            T1Fact::NoByteOffsetOverflow(vid(1), vid(2), 8),
        ]
        .into_iter()
        .collect()
    }

    fn effects() -> HashMap<InstId, EffectSummary> {
        let mut e = EffectSummary::pure();
        e.may_throw = true;
        e.may_call_user_code = true;
        e.reads.insert(Location::Elements(vid(1)));
        let mut m = HashMap::new();
        m.insert(iid(0), e);
        m
    }

    fn input_with(facts: HashSet<T1Fact>) -> (BTreeMap<FuncId, DpsFunctionInput>, DependencyGraph) {
        let mut ops = BTreeMap::new();
        ops.insert(iid(0), PcOp::TypedArrayLoad { arr: vid(1), idx: vid(2) });
        ops.insert(iid(1), PcOp::Return { val: Some(vid(3)) });
        let mut functions = BTreeMap::new();
        functions.insert(
            FuncId(1),
            DpsFunctionInput {
                func_id: FuncId(1),
                admitted: true,
                callees: vec![],
                facts,
                effects: effects(),
                ops,
            },
        );
        let mut summaries = DependencyGraph::default();
        summaries.nodes.insert(
            FuncId(1),
            crate::ir::summary::serialize::FunctionSummary {
                func_id: FuncId(1),
                name: "f1".to_string(),
                param_types: vec![],
                return_type: crate::ir::types::Type::I32 { range: None },
                effects: EffectSummary::pure(),
                facts: vec![],
                bytecode_hash: [0u8; 32],
                summary_hash: [3u8; 32],
            },
        );
        (functions, summaries)
    }

    #[test]
    fn native_when_every_witness_is_present() {
        let (functions, summaries) = input_with(full_facts());
        let input = DpsInput {
            functions: &functions,
            world_state: &world_state(),
            summaries: &summaries,
        };
        let plan = plan_dps(&input, &DpsPolicy::default());
        let f = plan.function(FuncId(1)).expect("planned");
        assert_eq!(f.choice, ExecutionChoice::Native);
        assert_eq!(f.reason, DecisionReason::FactsComplete);
        assert_eq!(f.direct_ops, 1);
        assert_eq!(f.helper_ops, 1); // the Return
        let direct = f.ops.iter().find(|o| o.choice == OpChoice::Direct).expect("direct op");
        assert_eq!(direct.inst, iid(0));
        assert!(!direct.facts.is_empty());
        // The raw load drops may_throw and may_call_user_code.
        assert!(direct.dropped.contains(&"may_throw".to_string()));
        assert!(direct.dropped.contains(&"may_call_user_code".to_string()));
        assert_eq!(f.dep_hashes, vec![[3u8; 32]]);
        let stats = plan.stats();
        assert_eq!((stats.native_functions, stats.vm_functions), (1, 0));
    }

    #[test]
    fn vm_when_a_witness_is_missing() {
        let mut facts = full_facts();
        facts.remove(&T1Fact::GcPin(vid(1)));
        let (functions, summaries) = input_with(facts);
        let input = DpsInput {
            functions: &functions,
            world_state: &world_state(),
            summaries: &summaries,
        };
        let plan = plan_dps(&input, &DpsPolicy::default());
        let f = plan.function(FuncId(1)).expect("planned");
        // The op falls back to a helper call; the function stays native
        // (a helper call is sound) but the plan records why.
        assert_eq!(f.direct_ops, 0);
        let helper = f.ops.iter().find(|o| o.inst == iid(0)).expect("op");
        assert_eq!(helper.choice, OpChoice::HelperCall);
        match &helper.reason {
            DecisionReason::MissingFact(s) => assert!(s.contains("GcPin"), "reason: {s}"),
            other => panic!("expected MissingFact, got {other:?}"),
        }
    }

    #[test]
    fn vm_when_not_admitted() {
        let (mut functions, summaries) = input_with(full_facts());
        functions.get_mut(&FuncId(1)).expect("f").admitted = false;
        let input = DpsInput {
            functions: &functions,
            world_state: &world_state(),
            summaries: &summaries,
        };
        let plan = plan_dps(&input, &DpsPolicy::default());
        let f = plan.function(FuncId(1)).expect("planned");
        assert_eq!(f.choice, ExecutionChoice::Vm);
        assert_eq!(f.reason, DecisionReason::NotAdmitted);
    }

    #[test]
    fn vm_when_world_mismatches() {
        let (functions, summaries) = input_with(full_facts());
        let state = WorldState {
            version: 9, // policy says 1
            world_hash: [7u8; 32],
            mutations: BTreeSet::new(),
        };
        let input = DpsInput {
            functions: &functions,
            world_state: &state,
            summaries: &summaries,
        };
        let plan = plan_dps(&input, &DpsPolicy::default());
        let f = plan.function(FuncId(1)).expect("planned");
        assert_eq!(f.choice, ExecutionChoice::Vm);
        assert!(matches!(f.reason, DecisionReason::WorldMismatch(_)));
    }

    #[test]
    fn vm_when_an_op_is_unmodeled() {
        let (mut functions, summaries) = input_with(full_facts());
        functions
            .get_mut(&FuncId(1))
            .expect("f")
            .ops
            .insert(iid(2), PcOp::Other);
        let input = DpsInput {
            functions: &functions,
            world_state: &world_state(),
            summaries: &summaries,
        };
        let plan = plan_dps(&input, &DpsPolicy::default());
        let f = plan.function(FuncId(1)).expect("planned");
        assert_eq!(f.choice, ExecutionChoice::Vm);
        assert!(matches!(f.reason, DecisionReason::UnmodeledOp(_)));
    }

    #[test]
    fn callee_fallback_propagates_to_the_caller() {
        let (mut functions, mut summaries) = input_with(full_facts());
        // f1 calls f2; f2 is not admitted.
        functions.get_mut(&FuncId(1)).expect("f").callees = vec![FuncId(2)];
        let mut ops2 = BTreeMap::new();
        ops2.insert(iid(0), PcOp::Const { val: PcConst::Int(1) });
        functions.insert(
            FuncId(2),
            DpsFunctionInput {
                func_id: FuncId(2),
                admitted: false,
                callees: vec![],
                facts: HashSet::new(),
                effects: HashMap::new(),
                ops: ops2,
            },
        );
        summaries.nodes.insert(
            FuncId(2),
            crate::ir::summary::serialize::FunctionSummary {
                func_id: FuncId(2),
                name: "f2".to_string(),
                param_types: vec![],
                return_type: crate::ir::types::Type::I32 { range: None },
                effects: EffectSummary::pure(),
                facts: vec![],
                bytecode_hash: [0u8; 32],
                summary_hash: [4u8; 32],
            },
        );
        summaries.edges.insert(FuncId(1), vec![FuncId(2)]);
        let input = DpsInput {
            functions: &functions,
            world_state: &world_state(),
            summaries: &summaries,
        };
        let plan = plan_dps(&input, &DpsPolicy::default());
        let f1 = plan.function(FuncId(1)).expect("f1");
        assert_eq!(f1.choice, ExecutionChoice::Vm);
        assert_eq!(
            f1.reason,
            DecisionReason::CalleeNotSpecialized(FuncId(2))
        );
        // With the policy relaxed, f1 may call into the VM.
        let relaxed = DpsPolicy {
            require_native_callees: false,
            ..DpsPolicy::default()
        };
        let plan2 = plan_dps(&input, &relaxed);
        assert_eq!(
            plan2.function(FuncId(1)).expect("f1").choice,
            ExecutionChoice::Native
        );
    }

    #[test]
    fn native_budget_is_filled_in_deterministic_order() {
        let (mut functions, summaries) = input_with(full_facts());
        functions.insert(
            FuncId(2),
            DpsFunctionInput {
                func_id: FuncId(2),
                admitted: true,
                callees: vec![],
                facts: full_facts(),
                effects: effects(),
                ops: {
                    let mut m = BTreeMap::new();
                    m.insert(iid(0), PcOp::TypedArrayLoad { arr: vid(1), idx: vid(2) });
                    m
                },
            },
        );
        let input = DpsInput {
            functions: &functions,
            world_state: &world_state(),
            summaries: &summaries,
        };
        let policy = DpsPolicy {
            max_native_functions: Some(1),
            ..DpsPolicy::default()
        };
        let plan = plan_dps(&input, &policy);
        assert_eq!(plan.function(FuncId(1)).expect("f1").choice, ExecutionChoice::Native);
        assert_eq!(plan.function(FuncId(2)).expect("f2").choice, ExecutionChoice::Vm);
        assert_eq!(
            plan.function(FuncId(2)).expect("f2").reason,
            DecisionReason::BudgetExhausted
        );
    }

    #[test]
    fn plan_round_trips_and_hash_is_stable() {
        let (functions, summaries) = input_with(full_facts());
        let input = DpsInput {
            functions: &functions,
            world_state: &world_state(),
            summaries: &summaries,
        };
        let plan = plan_dps(&input, &DpsPolicy::default());
        assert_eq!(compute_dps_hash(&plan), plan.plan_hash);
        let bytes = plan.to_bytes();
        let back = DpsPlan::from_bytes(&bytes).expect("decode");
        assert_eq!(back, plan);
        assert_eq!(compute_dps_hash(&back), plan.plan_hash);
        // Determinism: planning twice yields byte-identical plans.
        let plan2 = plan_dps(&input, &DpsPolicy::default());
        assert_eq!(plan2.to_bytes(), bytes);
        // The manifest entry carries the plan as C3 metadata.
        let (name, payload) = plan.manifest_entry();
        assert_eq!(name, DPS_MANIFEST_ENTRY_NAME);
        assert_eq!(payload, bytes);
    }

    #[test]
    fn tampered_plan_is_detected_by_its_hash() {
        let (functions, summaries) = input_with(full_facts());
        let input = DpsInput {
            functions: &functions,
            world_state: &world_state(),
            summaries: &summaries,
        };
        let mut plan = plan_dps(&input, &DpsPolicy::default());
        plan.functions.get_mut(&FuncId(1)).expect("f").direct_ops = 99;
        assert_ne!(compute_dps_hash(&plan), plan.plan_hash);
    }

    #[test]
    fn fact_ref_round_trips_for_the_closed_kind_vocabulary() {
        for f in full_facts() {
            let r = FactRef::from_t1_fact(&f).expect("mirror");
            assert_eq!(r.to_t1_fact(), Some(f), "round trip {f:?}");
        }
        // An unknown kind string is reported, never guessed.
        let bogus = FactRef::ExactType(1, "Float32Array".to_string());
        assert_eq!(bogus.to_t1_fact(), None);
    }

    #[test]
    fn policy_forbidding_native_yields_all_vm() {
        let (functions, summaries) = input_with(full_facts());
        let input = DpsInput {
            functions: &functions,
            world_state: &world_state(),
            summaries: &summaries,
        };
        let policy = DpsPolicy {
            allow_native: false,
            ..DpsPolicy::default()
        };
        let plan = plan_dps(&input, &policy);
        assert_eq!(plan.stats().native_functions, 0);
        assert_eq!(
            plan.function(FuncId(1)).expect("f").reason,
            DecisionReason::PolicyForbidsNative
        );
    }

    #[test]
    fn ops_without_an_admitted_package_become_helper_calls() {
        let (mut functions, summaries) = input_with(full_facts());
        functions
            .get_mut(&FuncId(1))
            .expect("f")
            .ops
            .insert(iid(2), PcOp::GetProp { obj: vid(1), key: vid(2) });
        let input = DpsInput {
            functions: &functions,
            world_state: &world_state(),
            summaries: &summaries,
        };
        let plan = plan_dps(&input, &DpsPolicy::default());
        let f = plan.function(FuncId(1)).expect("f");
        let getprop = f.ops.iter().find(|o| o.inst == iid(2)).expect("op");
        assert_eq!(getprop.choice, OpChoice::HelperCall);
        assert!(matches!(
            getprop.reason,
            DecisionReason::NoAdmittedPackage(_)
        ));
    }

    #[test]
    fn location_set_is_usable_in_effect_construction() {
        let mut ls = LocationSet::pure();
        ls.insert(Location::Elements(vid(1)));
        assert_eq!(ls.len(), 1);
    }
}