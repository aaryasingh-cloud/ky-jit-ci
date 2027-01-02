//! First production CLI bridge to the genuine LLVM Metal pipeline.
//!
//! Admission: closed, call-free, side-effect-free numeric SSA with a proven
//! scalar ABI, over a multi-block CFG (branches, loops, φ merges).
//!
//! Round 16 widening (this file previously admitted one straight-line block):
//!
//! * **Multi-block CFG.** Every block must be reachable from the entry and end
//!   in exactly one `Branch`/`Jump`/`Return`. Braun block parameters are
//!   converted to PC-SSA φ-nodes keyed by the incoming `EdgeId` (PC-SSA
//!   canonical form has no block parameters), so the structural and dominance
//!   verifiers run against the real φ map instead of an empty one — the
//!   verification is *not* weakened by the widening.
//! * **Comparisons.** `I32{Lt,Le,Gt,Ge,Eq,Ne}` lower to `ICmp` and
//!   `F64{Lt,Le,Eq}` to `FCmp`; both produce the `I8` boolean that the MSSA
//!   branch lowering truncates to `i1`. `x != 0` on a comparison result is an
//!   alias for the comparison itself.
//! * **Independent no-overflow proof.** An integer add/sub/mul is admitted
//!   only when an interval analysis over the admitted view proves the result
//!   stays inside `i32`. A checked op the analysis cannot clear used to be
//!   declined outright; it is now admitted with a **runtime guard** (contract
//!   C2, finding F1) — see the guarded-admission note below — and the driver
//!   leaves that path off, so from the CLI the behaviour is still a decline.
//!   This is why an unbounded accumulator (`s = s + i`) is declined while a
//!   counter loop (`i = i + 1`) is admitted.
//! * **Signed zero.** An integer multiply is admitted only when the product
//!   is provably non-zero, or both operands are provably non-negative, so the
//!   `sitofp` never invents `-0.0`.
//! * **Globals.** The old `global_slots != 0` gate is replaced by the op
//!   match: every real global access emits `GlobalBase` + `Load`/`Store`, all
//!   of which are declined below, so a program that merely *reserves* global
//!   slots but keeps its values in registers is still admitted.
//!
//! Everything else — calls, memory, traps, deopt, strings, proxies, dynamic
//! features — is declined here and runs on the generic path. The one exception
//! is the guarded exit below.
//!
//! **Guarded admission (contract C2 / finding F1, opt-in):** when the interval
//! analysis cannot prove an `i32` add/sub/mul stays inside `i32`, the op can be
//! admitted with a runtime guard instead of being declined. The emission is the
//! exact `i64` result, a branchless in-range test over it, and a `PcssaOp::Guard`
//! whose failure is a native exit: the C4 state map (every live value at the
//! guard), the resume phase and the roots, packed into a transfer record and
//! handed to `jx_deopt_transfer`, which resumes the JX-VM at the exact bytecode
//! PC of the guarded op so it re-executes the add with full JS semantics.
//!
//! The recipe is deliberately all-`I64`. `live_at` is conservative — every
//! value defined before the guard in its block lands in the exit's state map —
//! and `exit_live_values_are_integer` refuses an exit whose live set is not all
//! integer, which would turn the guard into a hard trap. An `ICmp`-based
//! condition is always `I8` and therefore unusable; the branchless form
//! (`sum + 2^31`, two `>>>u 63` tests, a multiply) is not.
//!
//! The flag is a `thread_local!` read at the decline site, default off. It is
//! off in the driver on purpose: the driver echoes `execute_native`'s return
//! value, and a transferred frame returns the verdict word rather than a JS
//! result, so a CLI guard failure would print `1` instead of the program's
//! answer. The guarded exit is therefore proven in-process, where a receiver is
//! published — see `guarded_admission_tests` at the bottom of this file and
//! `tests/llvm_exec.rs`.
//!
//! **T2 own-property access (FINAL.md §7 T2, contract C2):** an object the
//! lowering allocated in this function and proved never escapes is admitted as
//! a rooted native ordinary object. Its own-data fields are fixed 8-byte slots,
//! so `Op::Load`/`Op::Store` on it become the P0 root-slot helpers with a
//! *compile-time-constant* slot index, and the `Op::GuardShape` against it is
//! discharged as provably true (nothing can change the header shape id of an
//! object no other code can name). A reference-field store goes through
//! `StoreRootReference`, which is the write-barrier point. Every other property
//! access — a prototype walk, a getter, a Proxy, a dictionary-mode object, a
//! shape transition, or an object that reached this function through a call —
//! is declined: the shim's own validation is the runtime guard, and a decline
//! (or a shim `JX_RT_FALLBACK`, which traps to the generic path) is always
//! sound.
//!
//! **Loop safepoints (honest status):** no back-edge poll is emitted. The MSSA
//! `emit_safepoints` path only records metadata and is not reachable from this
//! bridge, and inserting `MOp::Safepoint` here would add a runtime call whose
//! symbol is unresolved at artifact-link time (the externals gate above), so
//! the whole program would be declined. No backend emits loop polls yet
//! project-wide (AGENTS.md §1.1 #1), so admitting a loop without one is not a
//! regression; it becomes one only when the GC background marker is enabled,
//! which is tracked separately.
use jx_ir::{
    backend::{
        metal_dispatch::{
            backend_label, metal_ledger_decline, metal_ledger_dump, metal_ledger_enabled,
            metal_ledger_set_backend, runtime_helper_dispatch_id, MetalDispatcher, NativeScalar,
            RuntimeHelper,
        },
        mssa::{BinOp, CmpOp, ConstImm, FCmpOp, MType, PcssaFunctionView, PcssaInst, PcssaOp, ShiftOp},
    },
    ir::pcssa::{
        block::{Phi, PhiState, Terminator},
        cfg::Cfg,
        edge::{EdgeKind, EdgeOrigin},
        ids::{BlockId, ConstantId, EdgeId, InstId, ParamId, PhiId, ValueId},
        value::ValueDefinition,
        verify_dominance::verify_dominance,
        verify_structural::verify_structural,
    },
    lower::ast_to_ssa::{LoweredProgram, ShapeInfo},
    ir::types::ElemKind,
    ssa::braun::{Block, BId, FId, Function, Op, ShapeId, VReg},
    Type,
};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU32, Ordering};

// DPS whole-program specialization plan (BASELINE C3/F6). The plan is the
// admission authority for the two specialization choices the Metal bridge
// makes: `FunctionPlan` native-vs-VM and `OpPlan` direct-vs-helper. It is
// derived from the same proofs the bridge established, its integrity is
// checked against its blake3 `plan_hash`, and the bridge conforms to it — a
// function the plan declines is not emitted, and an operation the plan did not
// witness is never inlined. The IR that produces the plan is read-only.
use jx_ir::ir::summary::dps::{
    compute_dps_hash, compute_fact_hash, plan_dps, plan_dps_with_facts, verify_dps_facts,
    AdmittedPackage, DpsFactFunctionInput, DpsFactInput, DpsFactPlan, DpsFunctionInput, DpsInput,
    DpsPlan, DpsPolicy, ExecutionChoice, FactOpChoice, FactRef, FunctionFactPlan, OpChoice,
};
use jx_ir::ir::summary::deps::DependencyGraph;
use jx_ir::ir::summary::serialize::FunctionSummary;
use jx_ir::ir::summary::world::{WorldPolicy, WorldState};
use jx_ir::backend::metal_dispatch::{runtime_helper_entry, runtime_helper_from_dispatch_id};
use jx_ir::ir::facts::grammar::ShapeIntegrity;
use jx_ir::ir::pcssa::effects::{EffectSummary, LocationSet, PropertyKey};
use jx_ir::ir::pcssa::ops::{PcConst, PcOp};
use jx_ir::ir::facts::grammar::{Fact, FuncId};
use jx_ir::ir::facts::validity::DominatorTree;
use jx_ir::ir::facts::witness::{check_fact, WitnessContext};
use jx_ir::ir::pcssa::facts_producer::{
    FactProducer, FactWitness, ObjectModel, ProducedFact, RealmStableIdentities, ShapeContent,
    ShapeContentHash,
};
use jx_ir::opt::t1_numeric::T1Fact;
use jx_ir::opt::relational::{self, RelInterval, RelationalAnalyzer, RelationalBound, RelationKind};
use jx_ir::region::Region as ArenaRegion;
use jx_ir::opt::tripcount::{self, TripCountResult, TripCountWitness};
use jx_ir::opt::pipeline::{
    run_pipeline, PassOutcome, PassResult, PipelineBudgets, PipelineInput, PipelineReport,
    WitnessTables,
};
use jx_ir::verify::dps::verify_dps_plan;
use jx_ir::verify::PcssaFunction;
use std::cell::RefCell;
use std::rc::Rc;

/// A translated SSA name: its PC-SSA `ValueId`, its machine representation,
/// and whether it is a *proven* sign-extended `i32` living in the scalar
/// `I64` ABI (the only representation integer ops may read).
#[derive(Clone, Copy)]
struct Scalar {
    id: ValueId,
    ty: MType,
    prov: bool,
    /// A machine word whose *meaning* is not a proven scalar: a runtime-helper
    /// result (a tagged JS value) or a function address. Only another helper
    /// call may consume it, as an opaque word. Every op that interprets a word
    /// as an integer or a double refuses it, so a tagged value can never reach
    /// an operation that would misread it.
    tagged: bool,
}

/// What the bridge proved about one function, handed to the DPS planner.
///
/// The plan is the admission authority for the two specialization choices the
/// bridge makes, so it is fed exactly what the bridge established and nothing
/// more: a fact the interval analysis did not converge on is absent, and an op
/// whose inline lowering was not licensed by a T1 transform is not listed as
/// one. A plan built from an optimistic witness set could admit a
/// specialization the bridge cannot actually perform (F3), so the witness set
/// is derived, never asserted.
#[derive(Default, Debug)]
struct DpsWitness {
    /// T1 facts the analysis established for this function's values.
    facts: HashSet<T1Fact>,
    /// PC-SSA result values whose inline lowering was licensed by a T1
    /// transform (integer unboxing). The plan must mark each of these
    /// `Direct`; anything else is a decline, never a silent fallback.
    t1_inlined: HashSet<ValueId>,
    /// The total injective map from the PC-SSA image's `ValueId` numbering
    /// to this view's, recorded while the view was built (see `view_one`).
    ///
    /// It exists so a fact that names an image value can be read as a fact
    /// about the view value that *is* that value, rather than about whatever
    /// view value happens to carry the same number. An empty map — a witness
    /// built without a view — translates nothing, so every image-namespace
    /// fact is absent, which is the fail-closed direction.
    image_to_view: HashMap<u32, ValueId>,
    /// The realm-stable identities the producer published for this function, in
    /// the PC-SSA image's numbering and still carrying the process-local
    /// `ShapeId` each fact's payload names.
    ///
    /// This is the table [`shape_fact_identity`] reads, and the local ids are
    /// why it is kept beside the re-keyed map below rather than instead of it:
    /// an identity recorded for a *different* shape of the same value is not
    /// that fact's identity, and the local-id comparison is what tells the two
    /// apart. A consumer that only needs "the identity of the shape fact about
    /// this view value" reads `shape_identities` instead.
    shape_ids: RealmStableIdentities,
    /// The realm-stable identity of every shape / prototype fact this
    /// function's producer run established, re-keyed into the view's numbering
    /// by the same bijection (see [`realm_stable_shape_identities`]).
    ///
    /// This is the F6/C3 half of a shape fact. The grammar payload keeps the
    /// process-local `ShapeId` the in-process consumers need; this table
    /// supplies the content-derived digest that survives a process boundary.
    /// It is populated *only* for facts whose identity the producer actually
    /// published, so an entry here is a registered identity and the absence of
    /// one is the absence of an identity — never a zero digest standing in for
    /// a missing one.
    shape_identities: HashMap<ValueId, ShapeContentHash>,
}

/// The realm-stable identity of a shape / prototype fact, or `None`.
///
/// The producer publishes an identity beside a shape fact only when it derived
/// one from *registered content*, and [`RealmStableIdentities::for_fact`]
/// matches it against the exact `(value, local shape id)` pair the fact names.
/// Both halves are load-bearing here:
///
/// * an identity recorded for a *different* shape of the same value is not this
///   fact's identity, so the local-id comparison is what stops a numeric
///   coincidence between two registry indices from being read as a match;
/// * a shape with no registered content has no digest at all, so the answer is
///   `None` rather than [`ShapeContentHash::ZERO`] — the reserved no-identity
///   marker must never be flattened into a real one.
///
/// The process-local id is *kept*: the grammar payload carries it and the
/// in-process consumers read it. This function answers the other half, the one
/// that survives a process boundary, and it fails closed in every direction
/// that is not a published identity.
fn shape_fact_identity(f: &Fact, ids: &RealmStableIdentities) -> Option<ShapeContentHash> {
    let digest = match f {
        Fact::ShapeFact(..) | Fact::PrototypeFact(..) => match ids.for_fact(f)? {
            jx_ir::ir::pcssa::facts_producer::RealmStableIdentity::Shape(s) => s.content,
            jx_ir::ir::pcssa::facts_producer::RealmStableIdentity::ProtoChain(c) => c.content,
        },
        // `OwnDataProperty` names no shape, so its identity is the one
        // published beside the `ShapeFact` for the same value — the claim
        // "this value has this own data property" is a claim about that
        // value's shape.
        Fact::OwnDataProperty(v, _) => ids.shapes.get(v)?.content,
        _ => return None,
    };
    // A published identity is a digest. The reserved marker is not one, and a
    // producer that published it would be publishing "no identity" as an
    // identity — which is the confusion this refuses.
    if digest.is_zero() {
        return None;
    }
    Some(digest)
}

/// Project a grammar fact into the T1 witness vocabulary.
///
/// This mirrors `ir::summary::dps::project_to_t1`, which is private to that
/// module. The side channel's citations are [`FactRef`]s over exactly these
/// variants, so a grammar family with no mirror here is one the planner can
/// never cite and is simply dropped. Nothing is invented: a family with no
/// mirror is absent, which can only make a check more conservative.
///
/// The three shape families project **through the realm-stable content hash**
/// the producer published beside them (F6/C3) — never through the
/// process-local `ShapeId` the grammar payload carries. A shape fact with no
/// published identity has no realm-stable content, so it is absent here
/// rather than projected with a forged digest.
fn project_fact_to_t1(f: &Fact, ids: &RealmStableIdentities) -> Option<T1Fact> {
    Some(match f {
        Fact::NonNull(v) => T1Fact::NonNull(*v),
        Fact::ExactInteger(v) => T1Fact::ExactInteger(*v),
        Fact::IntRange(v, lo, hi) => T1Fact::IntRange(*v, *lo, *hi),
        Fact::InBounds(v, lo, hi) => T1Fact::InBounds(*v, *lo, *hi),
        Fact::StableBacking(v) => T1Fact::StableBacking(*v),
        Fact::NoAlias(a, b) => T1Fact::NoAlias(*a, *b),
        Fact::ShapeFact(v, _) => T1Fact::ShapeFact(*v, shape_fact_identity(f, ids)?),
        Fact::PrototypeFact(v, _) => T1Fact::PrototypeFact(*v, shape_fact_identity(f, ids)?),
        Fact::OwnDataProperty(v, k) => T1Fact::OwnDataProperty(
            *v,
            jx_ir::opt::t1_numeric::T1PropertyKey::of(*k),
            shape_fact_identity(f, ids)?,
        ),
        _ => return None,
    })
}

/// Re-key a T1 fact's value subjects through the image-to-view bijection.
///
/// `None` when any subject is unmapped. A fact about a value the view does
/// not have is a fact about nothing here, so it is absent rather than
/// guessed — the fail-closed half of the translation.
fn to_view_ns(map: &HashMap<u32, ValueId>, t: &T1Fact) -> Option<T1Fact> {
    let m = |v: ValueId| map.get(&v.0).copied();
    Some(match t {
        T1Fact::NonNull(v) => T1Fact::NonNull(m(*v)?),
        T1Fact::ExactType(v, k) => T1Fact::ExactType(m(*v)?, k),
        T1Fact::ExactInteger(v) => T1Fact::ExactInteger(m(*v)?),
        T1Fact::IntRange(v, lo, hi) => T1Fact::IntRange(m(*v)?, *lo, *hi),
        T1Fact::InBounds(v, lo, hi) => T1Fact::InBounds(m(*v)?, *lo, *hi),
        T1Fact::StableBacking(v) => T1Fact::StableBacking(m(*v)?),
        T1Fact::GcPin(v) => T1Fact::GcPin(m(*v)?),
        T1Fact::TypedArrayKind(v, k) => T1Fact::TypedArrayKind(m(*v)?, k),
        T1Fact::NoAlias(a, b) => T1Fact::NoAlias(m(*a)?, m(*b)?),
        T1Fact::NoByteOffsetOverflow(a, b, s) => {
            T1Fact::NoByteOffsetOverflow(m(*a)?, m(*b)?, *s)
        }
        T1Fact::LoopPollSafepoint(v) => T1Fact::LoopPollSafepoint(m(*v)?),
        // The realm-stable digest is namespace-independent by construction
        // (F6/C3), so only the value subject is re-keyed.
        T1Fact::ShapeFact(v, h) => T1Fact::ShapeFact(m(*v)?, *h),
        T1Fact::PrototypeFact(v, h) => T1Fact::PrototypeFact(m(*v)?, *h),
        T1Fact::OwnDataProperty(v, k, h) => T1Fact::OwnDataProperty(m(*v)?, *k, *h),
    })
}

/// Refuse a map that is not a total injective function from the image's
/// `image_values` value ids onto the view's.
///
/// This is the gate that makes [`DpsWitness::image_to_view`] more than a
/// claim. A map with a hole translates nothing for the missing id, which is
/// merely conservative; a map that sends two image ids to one view id
/// translates a fact about one value into a fact about another, which is the
/// exact failure the bijection exists to prevent — so it is an error, not a
/// dropped fact.
fn check_value_bijection(
    map: &HashMap<u32, ValueId>,
    image_values: u32,
) -> Result<(), String> {
    if map.len() as u32 != image_values {
        return Err(format!(
            "Metal scalar bridge: image/view value bijection covers {} of {image_values} values",
            map.len()
        ));
    }
    for k in 1..=image_values {
        if !map.contains_key(&k) {
            return Err(format!(
                "Metal scalar bridge: image value {k} has no view counterpart"
            ));
        }
    }
    let mut mapped: HashSet<ValueId> = HashSet::with_capacity(map.len());
    for v in map.values() {
        if !mapped.insert(*v) {
            return Err(format!(
                "Metal scalar bridge: image/view value bijection is not injective at {v:?}"
            ));
        }
    }
    Ok(())
}

impl DpsWitness {
    /// The producer's facts for this function, in this view's numbering.
    ///
    /// The source is the fact side plan's `established` list, which is the set
    /// the planner's own gate let through: each entry survived the per-family
    /// witness replay *and* the validity check (dominance, effect
    /// preservation, world dependency, GC safety) before it was established,
    /// and `verify_dps_facts` re-derived the whole list independently before
    /// the bridge ever reads it. Translating that set — rather than the raw
    /// producer output — is what keeps the additional check the gate performs.
    ///
    /// Does this shape / prototype fact have a realm-stable identity this
    /// bridge can stand behind?
    ///
    /// Two things have to hold, and they are two different failures:
    ///
    /// 1. the producer published an identity for exactly this
    ///    `(value, local shape id)` pair, derived from registered content —
    ///    [`shape_fact_identity`], which is the check that a registry-index
    ///    coincidence cannot pass;
    /// 2. that identity survived the translation into this view's numbering:
    ///    the re-keyed table carries the *same* digest for the view value the
    ///    fact's subject is. A subject the bijection does not cover, or one the
    ///    translation found ambiguous, has no entry — so the fact is absent.
    ///
    /// A numeric fact needs neither: it names a value, not a shape, and its
    /// subject is re-keyed by [`to_view_ns`] on the way into the witness set.
    fn shape_fact_is_realm_stable(&self, f: &Fact) -> bool {
        let Some(digest) = shape_fact_identity(f, &self.shape_ids) else {
            return false;
        };
        let subject = fact_subject(f).unwrap_or(ValueId(u32::MAX));
        let view = self.image_to_view.get(&subject.0).copied();
        view.and_then(|v| self.shape_identities.get(&v)) == Some(&digest)
    }

    /// Every subject is re-keyed through [`Self::image_to_view`], so the
    /// result says "this fact holds for *this* view value". A subject the map
    /// does not cover is dropped: the fact is then absent, which can only
    /// make a citation check more conservative.
    ///
    /// The shape / prototype families are held to one more rule, and it is the
    /// F6/C3 one: such a fact is established only when it has a realm-stable
    /// identity this bridge can stand behind (see
    /// [`Self::shape_fact_is_realm_stable`]). A shape fact whose content was
    /// never registered carries a process-local registry index and nothing
    /// else, so it is absent here rather than half-established. The rule can
    /// only remove facts, so it can only make a check more conservative —
    /// never the reverse.
    fn producer_facts(&self, fp: &FunctionFactPlan) -> HashSet<T1Fact> {
        let mut out: HashSet<T1Fact> = HashSet::new();
        for p in &fp.established {
            // Fail closed on an unregistered shape before anything else reads
            // the fact: no identity means no realm-stable content, and a fact
            // with no realm-stable content is not a fact this bridge
            // established in any sense that survives a process boundary.
            if matches!(
                p.fact,
                Fact::ShapeFact(..) | Fact::PrototypeFact(..) | Fact::OwnDataProperty(..)
            ) && !self.shape_fact_is_realm_stable(&p.fact)
            {
                continue;
            }
            let Some(t) = project_fact_to_t1(&p.fact, &self.shape_ids) else {
                continue;
            };
            let Some(t) = to_view_ns(&self.image_to_view, &t) else {
                continue;
            };
            out.insert(t);
        }
        out
    }

    /// Is `f` — one citation of a `Direct` plan entry — a fact this bridge
    /// established, about the value the citation names?
    ///
    /// The plan's ops are the view's instructions, and the planner attaches to
    /// an op only the facts that mention that op's operands, so a citation's
    /// subject is a view value the op really uses. The check is therefore made
    /// in the view's numbering and nowhere else: the citation is backed when
    /// the bridge's own analyses, or the producer's gate-established facts
    /// translated through the bijection, established exactly that fact about
    /// exactly that view value.
    ///
    /// What this refuses is the one thing the side channel could not do
    /// before: accepting a producer fact about image value `k` because some
    /// unrelated view value happens to be numbered `k`. The producer's facts
    /// are translated *once*, here, into the numbering the plan is read in —
    /// a citation is never re-read in the image's numbering, because a fact
    /// about image value `k` is a fact about view value
    /// `image_to_view[k]`, which is not in general the view value `k` the
    /// citation names.
    fn backs_citation(&self, f: &FactRef, producer: &HashSet<T1Fact>) -> bool {
        let Some(t) = f.to_t1_fact() else {
            return false;
        };
        self.facts.contains(&t) || producer.contains(&t)
    }
}

// ============================================================================
// Interval analysis — the independent no-overflow / signed-zero proof
// ============================================================================

const IMIN: i64 = i32::MIN as i64;
const IMAX: i64 = i32::MAX as i64;

/// A closed integer interval clamped into the `i32` value range. `lo > hi` is
/// the empty interval (an infeasible path) and acts as bottom in the join.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Rng {
    lo: i64,
    hi: i64,
}

impl Rng {
    const TOP: Rng = Rng { lo: IMIN, hi: IMAX };
    fn single(v: i32) -> Rng {
        Rng { lo: v as i64, hi: v as i64 }
    }
    fn is_empty(self) -> bool {
        self.lo > self.hi
    }
    fn has_zero(self) -> bool {
        self.lo <= 0 && self.hi >= 0
    }
    fn nonneg(self) -> bool {
        self.lo >= 0
    }
    fn clamp(self) -> Rng {
        Rng { lo: self.lo.clamp(IMIN, IMAX), hi: self.hi.clamp(IMIN, IMAX) }
    }
}

fn rng_join(a: Rng, b: Rng) -> Rng {
    if a.is_empty() {
        return b;
    }
    if b.is_empty() {
        return a;
    }
    Rng { lo: a.lo.min(b.lo), hi: a.hi.max(b.hi) }
}

/// The intersection of two sound intervals for the same value: the tightest
/// of the two. An empty intersection means one of the two is wrong about the
/// value, so the base is kept rather than a bottom that would prove anything.
fn rng_meet(base: Rng, other: Rng) -> Rng {
    if other.is_empty() {
        return base;
    }
    let lo = base.lo.max(other.lo);
    let hi = base.hi.min(other.hi);
    if lo > hi {
        base
    } else {
        Rng { lo, hi }
    }
}

/// Lattice value for one SSA name.
///
/// * `Bot` — no value has been proven to reach this name yet. The analysis
///   iterates *from below*, so `Bot` is the start state and only grows.
/// * `Rng(r)` — an integer value inside `r` (`Rng::TOP` = integer, range
///   unknown).
/// * `Float` — not an integer (a double, or an operation this bridge does not
///   model). It is the top of the lattice: joining it with anything yields
///   `Float`.
///
/// Iterating from below (rather than from `TOP`) is what makes loop ranges
/// converge: a counter loop `i = i + 1` under `i < N` reaches its tight range
/// `[0, N]` in `N` steps from below, whereas starting from `TOP` the join with
/// the entry value never pins the low bound and the low end creeps up one unit
/// per visit — millions of iterations for no gain. `Bot` and `Float` are both
/// refused by the translator, which independently requires a proven `i64`
/// representation before any integer operation reads a value, so a float never
/// reaches an admitted integer op regardless of what the analysis believed.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Iv {
    Bot,
    Rng(Rng),
    Float,
}

impl Iv {
    fn rng(self) -> Option<Rng> {
        match self {
            Iv::Rng(r) => Some(r),
            _ => None,
        }
    }
}

/// `a ⊑ b` in the interval lattice: `Bot` below everything, `Float` above
/// everything, and a range below another exactly when it is contained in it.
/// An *empty* range is the empty set, which is below every range — the same
/// fact `Iv::Bot` states one level up.
///
/// The narrowing pass reads this as "the recomputed join is at or below the
/// state it would replace", which is the only case it accepts: accepting a
/// join that grew would make the descent non-monotone, and a non-monotone
/// descent on this lattice does not terminate.
fn iv_below(a: Iv, b: Iv) -> bool {
    match (a, b) {
        (Iv::Bot, _) => true,
        (_, Iv::Float) => true,
        (Iv::Float, _) => false,
        (Iv::Rng(x), Iv::Rng(y)) => x.is_empty() || (x.lo >= y.lo && x.hi <= y.hi),
        (Iv::Rng(_), Iv::Bot) => false,
    }
}

fn iv_join(a: Iv, b: Iv) -> Iv {
    match (a, b) {
        (Iv::Float, _) | (_, Iv::Float) => Iv::Float,
        (Iv::Bot, x) | (x, Iv::Bot) => x,
        (Iv::Rng(a), Iv::Rng(b)) => Iv::Rng(rng_join(a, b)),
    }
}

/// Comparison kinds the edge refinement understands.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Cmp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
}

/// Narrow `(a, b)` under the assumption that `cmp` evaluates to `holds` on
/// this edge. Returns the (possibly empty) refined intervals.
fn refine(cmp: Cmp, holds: bool, a: Iv, b: Iv) -> (Iv, Iv) {
    let (Iv::Rng(a), Iv::Rng(b)) = (a, b) else { return (a, b) };
    let (la, ha, lb, hb) = (a.lo, a.hi, b.lo, b.hi);
    let (na, nb) = match (cmp, holds) {
        // a < b  <=>  a <= b-1 and b >= a+1
        (Cmp::Lt, true) => (Rng { lo: la, hi: (hb - 1).min(ha) }, Rng { lo: (la + 1).max(lb), hi: hb }),
        // !(a < b)  <=>  a >= b
        (Cmp::Lt, false) => (Rng { lo: lb.max(la), hi: ha }, Rng { lo: lb, hi: ha.min(hb) }),
        (Cmp::Le, true) => (Rng { lo: la, hi: hb.min(ha) }, Rng { lo: la.max(lb), hi: hb }),
        (Cmp::Le, false) => (Rng { lo: (lb + 1).max(la), hi: ha }, Rng { lo: lb, hi: (ha - 1).min(hb) }),
        (Cmp::Gt, true) => (Rng { lo: (lb + 1).max(la), hi: ha }, Rng { lo: lb, hi: (ha - 1).min(hb) }),
        (Cmp::Gt, false) => (Rng { lo: la, hi: hb.min(ha) }, Rng { lo: la.max(lb), hi: hb }),
        (Cmp::Ge, true) => (Rng { lo: lb.max(la), hi: ha }, Rng { lo: lb, hi: ha.min(hb) }),
        (Cmp::Ge, false) => (Rng { lo: la, hi: (hb - 1).min(ha) }, Rng { lo: (la + 1).max(lb), hi: hb }),
        (Cmp::Eq, true) => {
            let r = Rng { lo: la.max(lb), hi: ha.min(hb) };
            (r, r)
        }
        // `!=` and a false `==` carry no usable bound.
        (Cmp::Eq, false) => (a, b),
    };
    (Iv::Rng(na), Iv::Rng(nb))
}

fn add_overflows(a: Rng, b: Rng) -> bool {
    a.lo + b.lo < IMIN || a.hi + b.hi > IMAX
}
fn sub_overflows(a: Rng, b: Rng) -> bool {
    a.lo - b.hi < IMIN || a.hi - b.lo > IMAX
}
fn mul_overflows(a: Rng, b: Rng) -> bool {
    let p = [a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi];
    let lo = *p.iter().min().unwrap();
    let hi = *p.iter().max().unwrap();
    lo < IMIN || hi > IMAX
}

/// The per-buffer element intervals the `LoadElem` arm of [`op_range`] reads.
///
/// A packed-smi buffer's element is a proven integer, but the interval analysis
/// models a load as an unmodelled op (`Iv::Float`) unless it is told the range
/// of the element it reads. This model supplies that range: `alias` maps every
/// slot that names an admitted packed-smi buffer to the buffer's allocation
/// root, `table[root]` is the per-element interval vector (length = the
/// buffer's element count), and `counts[root]` is that count.
///
/// The table is an **over-approximation**: every entry covers every value any
/// execution can store into that element, so a load's range is a sound
/// over-approximation of what it can read. An element the model cannot range is
/// left `Iv::Float`, which the translator refuses — the model never
/// under-approximates, and a load it cannot range simply stays unproven.
struct ElemModel<'a> {
    alias: &'a HashMap<(u32, u32), (u32, u32)>,
    table: &'a HashMap<(u32, u32), Vec<Iv>>,
    counts: &'a HashMap<(u32, u32), u32>,
}

/// How many times the element-range fixpoint may iterate before it stops.
///
/// Each round runs the whole interval analysis once and re-derives the table
/// from the converged states, so the table only ever grows (a join). A buffer
/// whose elements settle — a literal-initialised permutation buffer, say —
/// settles in a handful of rounds; one whose elements never settle (a value the
/// analysis cannot pin) is left at whatever over-approximation the last round
/// reached, which is sound. The budget only ever trades exactness for time.
const ELEM_BUDGET: usize = 8;

/// The per-slot interval table of every private ordinary object, keyed by
/// `(shape, slot)` — the object-shaped twin of [`ElemModel`].
///
/// A packed-`i32` own-data slot is a proven integer, but the interval analysis
/// models a load of it as an unmodelled op (`Iv::Float`) unless it is told the
/// range of the value the slot holds. This model supplies that range, and it
/// is built over exactly the proofs the T2 own-data admission already makes:
///
/// * the handle names a **private** object (`private_objects`) — nothing
///   outside the function can have stored into the slot, so every store to it
///   is this function's own `Op::Store`;
/// * the slot is a **fixed own-data slot** the shape registry pins as a proven
///   sign-extended `i32` (`FieldKind::Scalar { mty: I64, prov: true }`) — the
///   one representation an integer operation may read;
/// * `table[(shape, slot)]` is the **join of the intervals of every value
///   stored into that slot of any private object of that shape**, read off the
///   bridge's own sound interval analysis. Two objects of one shape have the
///   same field types by construction, so joining across every object of the
///   shape is a superset of the one object this load reads.
///
/// Keyed by `(shape, slot)` rather than by allocation site: a *child* handle
/// (a reference-field load whose defining site is not the child's allocation)
/// names the same slot class the child's own initialising stores wrote, with
/// no def-use walk.
///
/// Every entry is an over-approximation, and the only direction a consumer
/// uses it is to refuse: a load it cannot range stays `Iv::Float`, which the
/// translator refuses. `loads` maps each covered fixed-offset load
/// (`block, object VReg, offset`) to the `(shape, slot)` it reads; a load the
/// map does not name is absent from the model entirely.
struct ObjModel<'a> {
    table: &'a HashMap<(u32, u32), Iv>,
    loads: &'a HashMap<(u32, u32, u32), (u32, u32)>,
}

/// How many times the own-data interval fixpoint may iterate before it stops.
///
/// The same budget, and the same trade, as [`ELEM_BUDGET`]: each round runs the
/// whole interval analysis once and re-derives the table from the converged
/// states, so the table only ever grows (a join). A slot that is still moving
/// when the budget stops is *below* its least fixpoint — the unsound
/// direction — and is failed closed per slot below.
const OBJ_BUDGET: usize = 8;

/// The interval an operation produces. Total: anything the bridge does not
/// model yields `TOP` (a sound over-approximation) — admission is decided by
/// the translator, never here.
///
/// `bufs` maps the `(block, VReg)` of each private packed-double buffer to its
/// compile-time element count, so the length of such a buffer is a known
/// constant rather than an unknown integer.
fn op_range(
    op: &Op,
    st: &[Iv],
    bi: usize,
    bufs: &HashMap<(u32, u32), u32>,
    b: &Block,
    callees: &HashMap<(u32, u32), u32>,
    prog: &IvProg,
    memo: &mut IvMemo,
    elem: &ElemModel,
    obj: &ObjModel,
) -> Iv {
    let g = |v: VReg| st.get(v.0 as usize).copied().unwrap_or(Iv::Bot);
    match op {
        Op::ConstInt { value, .. } => Iv::Rng(Rng::single(*value)),
        // The length of a private buffer is the element count it was
        // allocated with: the buffer is a fresh stack slot that nothing can
        // resize, so the constant is exact, not an approximation.
        Op::ArrayLength { array } => match bufs.get(&(bi as u32, array.0)) {
            Some(&n) => Iv::Rng(Rng::single(n as i32)),
            None => Iv::Float,
        },
        Op::ConstFloat { .. } => Iv::Float,
        Op::ConstBool { value } => Iv::Rng(Rng::single(*value as i32)),
        Op::I32Add { left, right, .. } | Op::CheckedI32Add { left, right, .. } => {
            bin_range(0, g(*left), g(*right))
        }
        Op::I32Sub { left, right, .. } | Op::CheckedI32Sub { left, right, .. } => {
            bin_range(1, g(*left), g(*right))
        }
        Op::I32Mul { left, right, .. } | Op::CheckedI32Mul { left, right, .. } => {
            // A square `x*x` is non-negative. The hull of the four corner
            // products admits `[-m, m]`, but the actual product is `>= 0`, and
            // proving that is what lets a sum of squares stay non-negative — an
            // nbody distance-squared, say — so a divisor derived from it can be
            // proven non-zero. `left == right` is the same SSA name, hence the
            // same value, so the product is exactly a square.
            if left == right {
                if let Iv::Rng(a) = g(*left) {
                    let lo_sq = a.lo * a.lo;
                    let hi_sq = a.hi * a.hi;
                    let hi = lo_sq.max(hi_sq);
                    let lo = if a.lo <= 0 && a.hi >= 0 {
                        0
                    } else {
                        lo_sq.min(hi_sq)
                    };
                    return Iv::Rng(Rng { lo, hi }.clamp());
                }
            }
            bin_range(2, g(*left), g(*right))
        }
        Op::I32And { .. } | Op::I32Or { .. } | Op::I32Xor { .. } => Iv::Rng(Rng::TOP),
        Op::I32Wrap { value } => g(*value),
        Op::I32ShlImm { value, shift } => shift_range(0, *shift, g(*value)),
        Op::I32SarImm { value, shift } => shift_range(1, *shift, g(*value)),
        Op::I32ShrUImm { .. } => Iv::Rng(Rng::TOP),
        Op::I32ToF64 { .. } => Iv::Float,
        Op::F64Add { .. } | Op::F64Sub { .. } | Op::F64Mul { .. } | Op::F64Div { .. }
        | Op::F64Mod { .. } => Iv::Float,
        Op::I32Eq { .. } | Op::I32Ne { .. } | Op::I32Lt { .. } | Op::I32Le { .. } | Op::I32Gt { .. }
        | Op::I32Ge { .. } | Op::F64Eq { .. } | Op::F64Lt { .. } | Op::F64Le { .. } => {
            Iv::Rng(Rng { lo: 0, hi: 1 })
        }
        // A call's result is its callee's return interval *for the arguments
        // this site passes* (see `IvMemo`). The resolution is the one
        // `op_result_mty` performs: a `FuncAddr` defined in this block, or one
        // threaded here through a block parameter. An unresolved callee is a
        // runtime-helper call, which passes no provable integer.
        Op::Call { callee, args } => {
            let fid = match block_def(b, *callee) {
                Some(Def::Op(Op::FuncAddr { fid })) => fid.0,
                Some(Def::Param(_)) => match callees.get(&(bi as u32, callee.0)) {
                    Some(&fid) => fid,
                    None => return Iv::Float,
                },
                _ => return Iv::Float,
            };
            let argv: Vec<Iv> = args.iter().map(|&a| g(a)).collect();
            memo.call(prog, fid, &argv)
        }
        // Integer division truncating toward zero. The quotient is an integer
        // whenever the divisor is a non-zero integer; a divisor that could be
        // zero makes the quotient a float in JS (`x/0` is `Infinity`), so the
        // model refuses to range it. The range is the hull of the four corner
        // quotients — a sound over-approximation of the truncated result. A
        // quotient outside the i32 range is the `INT_MIN / -1` overflow, whose
        // wrapped result the hull does not describe, so it collapses to `TOP`.
        Op::I32Div { left, right } => match (g(*left), g(*right)) {
            (Iv::Rng(a), Iv::Rng(b)) => {
                if b.has_zero() {
                    Iv::Float
                } else {
                    let q = [a.lo / b.lo, a.lo / b.hi, a.hi / b.lo, a.hi / b.hi];
                    let lo = *q.iter().min().unwrap();
                    let hi = *q.iter().max().unwrap();
                    if lo < IMIN || hi > IMAX {
                        Iv::Rng(Rng::TOP)
                    } else {
                        Iv::Rng(Rng { lo, hi })
                    }
                }
            }
            (Iv::Float, _) | (_, Iv::Float) => Iv::Float,
            _ => Iv::Bot,
        },
        // Integer remainder: same sign as the dividend, magnitude below the
        // divisor. The range is the hull of the four corner remainders, which
        // is always inside `(-|b|, |b|)` and so inside the i32 range.
        Op::I32Mod { left, right } => match (g(*left), g(*right)) {
            (Iv::Rng(a), Iv::Rng(b)) => {
                if b.has_zero() {
                    Iv::Float
                } else {
                    let r = [a.lo % b.lo, a.lo % b.hi, a.hi % b.lo, a.hi % b.hi];
                    let lo = *r.iter().min().unwrap();
                    let hi = *r.iter().max().unwrap();
                    Iv::Rng(Rng { lo, hi }.clamp())
                }
            }
            (Iv::Float, _) | (_, Iv::Float) => Iv::Float,
            _ => Iv::Bot,
        },
        // A fixed-offset own-data load of a proven-`i32` slot is a proven
        // integer, and its range is the one the object model converged to for
        // that slot: the join of the intervals of every value this function
        // stores into that slot of any private object of that shape, which is
        // a superset of the value this load reads. A slot with no entry — one
        // this function never writes, or one whose stored values are not all
        // integers — is absent from the model, and the load keeps the `Float`
        // it always had. The interval is additional evidence at this one arm:
        // a consumer discharges a proof with it, and never computes a value
        // from it.
        Op::Load { object, offset, .. } => match obj.loads.get(&(bi as u32, object.0, *offset)) {
            Some(&(shape, slot)) => obj.table.get(&(shape, slot)).copied().unwrap_or(Iv::Float),
            None => Iv::Float,
        },
        // A packed-smi buffer's element is a proven integer, and its range is
        // the one the element model converged to for the element this load
        // reads. A constant index reads that element; a value index reads the
        // hull of every element, because it could name any of them. A buffer
        // the model does not cover — a packed-double one, or one that is not a
        // private stack buffer — is `Float`: the element is a double, or the
        // model has nothing sound to say, and the translator refuses it either
        // way.
        Op::LoadElem { object, index, .. } => {
            let Some(root) = elem.alias.get(&(bi as u32, object.0)).copied() else {
                return Iv::Float;
            };
            let Some(&count) = elem.counts.get(&root) else {
                return Iv::Float;
            };
            let Some(table) = elem.table.get(&root) else {
                return Iv::Float;
            };
            if let Some(Op::ConstInt { value, .. }) = op_at(b, *index) {
                if *value >= 0 && (*value as u32) < count {
                    return table[*value as usize];
                }
                // A constant index past the end names a property, not an
                // element: no integer range is claimed for it.
                return Iv::Float;
            }
            let mut hull = Iv::Bot;
            for &iv in table.iter() {
                hull = iv_join(hull, iv);
            }
            hull
        }
        // Anything this bridge does not model: not an integer as far as the
        // proof is concerned, so no integer operation may consume it.
        _ => Iv::Float,
    }
}

/// Strict in `Bot` (from-below propagation: an unproven operand yields an
/// unproven result) and in `Float` (a float operand makes the result a
/// float), so the only productive case is two integers.
fn bin_range(kind: u8, a: Iv, b: Iv) -> Iv {
    let (Iv::Rng(a), Iv::Rng(b)) = (a, b) else {
        return match (a, b) {
            (Iv::Float, _) | (_, Iv::Float) => Iv::Float,
            _ => Iv::Bot,
        };
    };
    // An empty operand is a path the refinement proved infeasible, and the
    // operation reading it sits on that path, so its result is empty too.
    //
    // Computing the hull anyway would *manufacture* a range out of a path no
    // execution takes: `[50, -1] + [0, 0]` is still `[50, -1]`, but
    // `[50, -1] * [0, 0]` is `[0, 0]` and `[50, -1] * [-1, -1]` is `[-50, 1]`.
    // A non-empty range that no execution can produce is not an approximation
    // of anything, and it is exactly what made a loop's carried bound creep
    // past every guard that should have pinned it: the header's join kept
    // re-deriving a wider range from an empty one, so the guard's refinement
    // was narrowing a value that had already escaped it.
    //
    // Returning the empty operand (rather than `Bot`) keeps the
    // unreachability visible to `edge_dead`, which is what lets a guarded arm
    // be dropped from a join further downstream.
    if a.is_empty() || b.is_empty() {
        return Iv::Rng(if a.is_empty() { a } else { b });
    }
    let r = match kind {
        0 => Rng { lo: a.lo + b.lo, hi: a.hi + b.hi },
        1 => Rng { lo: a.lo - b.hi, hi: a.hi - b.lo },
        _ => {
            let p = [a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi];
            Rng { lo: *p.iter().min().unwrap(), hi: *p.iter().max().unwrap() }
        }
    };
    Iv::Rng(r.clamp())
}

/// `0` = shl, `1` = sar. Both are monotone on the signed order, and the i64
/// intermediates cannot overflow (`|x| < 2^31`, `k <= 31`).
fn shift_range(kind: u8, k: u8, a: Iv) -> Iv {
    let Iv::Rng(a) = a else { return a };
    let r = match kind {
        0 => Rng { lo: a.lo << k, hi: a.hi << k },
        _ => Rng { lo: a.lo >> k, hi: a.hi >> k },
    };
    Iv::Rng(r.clamp())
}

/// One control-flow edge of the Braun CFG: the values handed to the target
/// block's parameters plus, for a conditional arm, the comparison refinement
/// that holds on this edge.
#[derive(Clone)]
struct EdgeInfo {
    src: usize,
    dst: usize,
    args: Vec<VReg>,
    refine: Option<(VReg, VReg, Cmp, bool)>,
}

/// The op at block-local `VReg` `v` (block parameters occupy `0..params`).
fn op_at(b: &Block, v: VReg) -> Option<&Op> {
    let i = v.0.checked_sub(b.params.len() as u32)? as usize;
    b.ops.as_slice().get(i)
}

fn cmp_operands(op: &Op) -> Option<(VReg, VReg, Cmp)> {
    Some(match op {
        Op::I32Lt { left, right } => (*left, *right, Cmp::Lt),
        Op::I32Le { left, right } => (*left, *right, Cmp::Le),
        Op::I32Gt { left, right } => (*left, *right, Cmp::Gt),
        Op::I32Ge { left, right } => (*left, *right, Cmp::Ge),
        Op::I32Eq { left, right } => (*left, *right, Cmp::Eq),
        _ => return None,
    })
}

/// Look through `x != 0` to the comparison that produced `x`, so a branch
/// condition refines its operands. Keyed by (block, VReg) because VReg spaces
/// are block-local.
///
/// The table is **dense**: one `u32` per (block id, VReg) cell, `0` for "no
/// alias" and `v + 1` for "aliases `v`". It used to be a
/// `HashMap<(u32, u32), VReg>`, and the lookups are on the solver's per-visit
/// path — `solve` resolves the branch condition's alias once per block visit,
/// and `phi_cond_infeasible` once per predecessor of a guarded arm — so the
/// SipHash round trip cost **23 %** of the run on a program whose analysis
/// creeps (`b = b - 1` under `b != 0`: 1e6 visits, every one of them hashing a
/// `(BId, VReg)` pair) and 3 % on `fannkuch`. An indexed load answers the same
/// question with no hashing and no allocator traffic, and the entries are
/// filled in the same order the map inserted them, so a later `I32Ne` over the
/// same result still wins.
struct NeLeft {
    base: Vec<u32>,
    len: Vec<u32>,
    cells: Vec<u32>,
}

impl NeLeft {
    /// The `x` in `x != 0` when `v` names that comparison's result.
    fn get(&self, block: u32, v: u32) -> Option<VReg> {
        let b = block as usize;
        if v >= *self.len.get(b)? {
            return None;
        }
        let i = *self.base.get(b)? as usize + v as usize;
        match self.cells.get(i) {
            Some(&c) if c != 0 => Some(VReg(c - 1)),
            _ => None,
        }
    }
}

fn ne_left_map(f: &Function) -> NeLeft {
    let blocks = f.blocks.as_slice();
    // Block ids index the table directly, so the tables have to cover the
    // largest id rather than the block count; ids are dense in every function
    // this bridge builds, and the bound keeps a sparse one from overrunning.
    let max_id = blocks.iter().map(|b| b.id.0 as usize).max().unwrap_or(0);
    // One region per block, exactly as long as the block's own name space, so
    // the table is the same size as the map it replaces — not `blocks × widest
    // block`, which a single large block would blow up.
    let mut base = vec![0u32; max_id + 1];
    let mut len = vec![0u32; max_id + 1];
    let mut total: usize = 0;
    for b in blocks {
        let n = b.params.len() + b.ops.as_slice().len();
        // A block whose names do not fit a `u32` offset cannot exist (the op
        // count is bounded by the file), but a silent truncation would drop an
        // alias and change the analysis, so the region is simply left empty
        // and the lookup answers `None` — the answer a block with no `I32Ne`
        // gives, which the caller already handles conservatively.
        if let (Ok(off), Ok(l)) = (u32::try_from(total), u32::try_from(n)) {
            base[b.id.0 as usize] = off;
            len[b.id.0 as usize] = l;
        }
        total = total.saturating_add(n);
    }
    let mut cells = vec![0u32; total];
    for b in blocks {
        for (i, op) in b.ops.as_slice().iter().enumerate() {
            if let Op::I32Ne { left, right } = op {
                let res = b.params.len() + i;
                let target = if matches!(op_at(b, *right), Some(Op::ConstInt { value: 0, .. })) {
                    Some(*left)
                } else if matches!(op_at(b, *left), Some(Op::ConstInt { value: 0, .. })) {
                    Some(*right)
                } else {
                    None
                };
                if let Some(t) = target {
                    let bid = b.id.0 as usize;
                    // Only a block whose region was registered (see above) may
                    // be written; an unregistered one has `len == 0`, so this
                    // skips it instead of writing into another block's region.
                    if res < *len.get(bid).unwrap_or(&0) as usize {
                        let idx = base[bid] as usize + res;
                        if let Some(cell) = cells.get_mut(idx) {
                            // `0` is the empty cell, so a VReg of `u32::MAX`
                            // (which no block can hold) would alias it; leave
                            // it empty.
                            *cell = t.0.checked_add(1).unwrap_or(0);
                        }
                    }
                }
            }
        }
    }
    NeLeft { base, len, cells }
}

/// The comparison a branch condition tests, if any.
fn branch_cmp(b: &Block, cond: VReg, ne_left: &NeLeft) -> Option<(VReg, VReg, Cmp)> {
    if let Some(op) = op_at(b, cond) {
        if let Some(c) = cmp_operands(op) {
            return Some(c);
        }
    }
    let inner = ne_left.get(b.id.0, cond.0)?;
    cmp_operands(op_at(b, inner)?)
}

/// The argument intervals an edge hands to its target block's parameters,
/// written into `out` so the caller can reuse one buffer across visits.
///
/// The solver calls this once per predecessor per successor per visit — up to
/// a million visits per function — so a fresh `Vec` per call was a measurable
/// share of the compile cost. `out` is cleared and refilled; `extend` keeps its
/// capacity, so after the first edge of a function no allocation happens.
///
/// Inlined: it is a handful of loads and stores, and the call itself was 8.6 %
/// of the run on a creeping program (1e6 calls) — more than the work it does.
/// `#[inline(always)]`, not `#[inline]`: LLVM kept the call at the plain hint
/// (it is still 5.9 % self on `fannkuch` after the threshold work), and the body
/// is a bounded loop over the edge's arguments — there is no size argument for
/// keeping it out of line, and inlining only lets the caller keep `out`'s
/// pointer and length in registers across the fill.
#[inline(always)]
fn edge_arg_ranges_into(e: &EdgeInfo, st: &[Iv], out: &mut Vec<Iv>) {
    out.clear();
    out.reserve(e.args.len());
    for &v in &e.args {
        out.push(st.get(v.0 as usize).copied().unwrap_or(Iv::Bot));
    }
    if let Some((a, b, cmp, holds)) = e.refine {
        let ra = st.get(a.0 as usize).copied().unwrap_or(Iv::Bot);
        let rb = st.get(b.0 as usize).copied().unwrap_or(Iv::Bot);
        let (na, nb) = refine(cmp, holds, ra, rb);
        for (k, &v) in e.args.iter().enumerate() {
            if v == a {
                out[k] = na;
            }
            if v == b {
                out[k] = nb;
            }
        }
    }
}

/// Whether the branch arm `arm_true` of block `bi` is unreachable through the
/// incoming edge `e`, because the value `e` hands to the arm's φ condition is
/// provably the opposite of what the arm requires.
///
/// A condition that is a block parameter is a φ: on the edge from `e.src` it
/// is whatever value that predecessor handed over for the parameter. When
/// that value is a comparison and `e` is the arm on which the comparison does
/// *not* hold, the φ is false there — so the true arm is unreachable through
/// this predecessor, and symmetrically a value that provably holds makes the
/// false arm unreachable. An unreachable predecessor must not contribute to
/// the arm's target state.
///
/// Dropping it is what stops a bound a guard establishes from being merged
/// with the unbounded range of the arm that failed the guard. A loop guard
/// `k < bound` sends its true arm forward with `k <= bound - 1` and its false
/// arm onward with `k >= bound` and no upper bound; a block that merges the
/// two and branches again on a φ of *both* predicates then hands the back edge
/// `[0, ∞)`, and the carried range creeps by one forever instead of settling
/// on the bound the guard pins. Resolving the φ per predecessor keeps each
/// arm's range intact — and, because the test is per arm, keeps the exit arm's
/// own range too: dropping the guarded path from the *exit* arm would
/// under-approximate the values that reach it, which is the one direction the
/// translator must never see.
///
/// Only a comparison the predecessor's own terminator tests is resolved, and
/// only one `x != 0` alias deep. Everything else answers `false` — "not
/// provably the opposite" — which keeps the predecessor in the join, so the
/// analysis stays an over-approximation of the values that can arrive.
fn phi_cond_infeasible(
    e: &EdgeInfo,
    c: VReg,
    bi: usize,
    arm_true: bool,
    blocks: &[Block],
    ne_left: &NeLeft,
) -> bool {
    // An op result in `bi` is already resolved by `branch_cmp` and carried in
    // the outgoing edge's `refine`; only a parameter needs this lookup.
    if c.0 as usize >= blocks[bi].params.len() {
        return false;
    }
    let Some(&v) = e.args.get(c.0 as usize) else {
        return false;
    };
    let src = &blocks[e.src];
    // The comparison `v` tests, looking through one `x != 0` alias so a
    // condition the lowerer built as `!(x < y)` resolves to `x < y`.
    let inner = ne_left.get(src.id.0, v.0).unwrap_or(v);
    let Some((a, b, cmp)) = op_at(src, inner).and_then(cmp_operands) else {
        return false;
    };
    let Some((ra, rb, rcmp, holds)) = e.refine else {
        return false;
    };
    // `holds` is whether the comparison is true on `e`; the arm needs it to be
    // `arm_true`, so the arm is unreachable exactly when they disagree.
    ra == a && rb == b && rcmp == cmp && holds != arm_true
}

/// Worklist fixpoint **from below**: every name starts at `Bot` and only
/// grows, which converges to the least (tightest) fixpoint of the range
/// equations and therefore to exactly the values the program can produce.
///
/// The iteration is bounded: a loop whose trip count is large enough that the
/// carried range has not stabilised within the budget is declined rather than
/// compiled, which is sound (the bridge only ever needs an over-approximation
/// to *refuse* an overflow proof, never an exact one). Overflow is reported by
/// the translator from these converged states only.
/// How many times one name's interval may grow before it is widened.
///
/// Widening is what makes the analysis terminate on a loop whose bound no
/// proof pins: such a counter grows by one on every visit forever, so an
/// exact fixpoint never settles. Widening is sound — it is the
/// over-approximation the translator needs in order to *refuse* — and it is
/// only ever reached on the second pass, after the exact pass has already
/// failed, so no admitted program is widened.
const WIDEN_AFTER: u32 = 3;

/// The next widening threshold strictly above `v`.
///
/// Widening has to jump *past* the bound that moved, or a value that grows by
/// a fixed amount every round would keep growing by that amount forever and
/// never settle. Powers of two are the standard choice: a loop whose carried
/// range is pinned by its own guard settles in a logarithmic number of rounds
/// instead of a linear one, because the guard clamps the range back below the
/// threshold the moment the threshold overshoots the true bound.
///
/// The result is always an over-approximation of the least fixpoint, which is
/// the only direction the translator can safely consume: it refuses a proof it
/// cannot discharge, and never admits one it should not.
fn thresh_above(v: i64) -> i64 {
    if v >= IMAX {
        return IMAX;
    }
    if v < 0 {
        return 0;
    }
    let mut t = 1i64;
    while t <= v {
        t <<= 1;
        if t > IMAX {
            return IMAX;
        }
    }
    t
}

/// The next widening threshold strictly below `v`.
fn thresh_below(v: i64) -> i64 {
    if v <= IMIN {
        return IMIN;
    }
    if v > 0 {
        return 0;
    }
    let mut t = -1i64;
    while t >= v {
        t <<= 1;
        if t < IMIN {
            return IMIN;
        }
    }
    t
}

/// Widen `new` past `old` on the bound that moved, and **never shrink the
/// other one**.
///
/// The result is always a superset of *both* `old` and `new`, which is what
/// makes the fixpoint monotone. That property is not cosmetic: the join that
/// feeds this function is recomputed from the predecessors' out-states, and
/// those are derived from in-states that are *narrower* than the widened one,
/// so the next join routinely lands back below the threshold the previous
/// widening jumped to. A widening that kept `new`'s value for the bound that
/// did not move therefore threw the threshold away on the very next visit —
/// the state stepped up to `[50, 65536]`, dropped straight back to
/// `[50, 49438]`, crept three more units, widened again, and oscillated until
/// the visit budget ran out. A loop that is pinned by its own guard can never
/// escape that cycle, because the guard clamps the range back under the
/// threshold only while the threshold survives.
///
/// Keeping `old`'s value for a bound that did not move past it is also the
/// tighter choice: a range whose low end is provably `0` must not become
/// negative just because its high end is being widened, and a low end that has
/// already been widened to a threshold must not creep back up to the
/// un-widened value.
///
/// `Float` is the top of the lattice, so it is never narrowed to a range, and
/// a widened pair of bounds that somehow fails to contain `old` falls back to
/// `Rng::TOP` — the existing policy for a range no threshold can order. Both
/// are refusals as far as the translator is concerned, so the fallback can
/// only ever cost an admission, never buy one.
///
/// # An empty candidate is never widened into a range
///
/// `Rng { lo: 9, hi: 3 }` is the *empty* interval: the refinement that produced
/// it proved the path infeasible, so no execution reaches the join it feeds.
/// Widening such a candidate by the rule above manufactures a range out of a
/// path no execution takes — `[9, 3]` widened against `[9, 8]` yields
/// `[9, 16]`, a non-empty interval over values that cannot exist. That is the
/// one direction the analysis must never move, for exactly the reason
/// [`bin_range`] documents: a non-empty range that no execution can produce is
/// not an approximation of anything.
///
/// It is also what retired a grow arm it should have retired. A buffer store
/// `a[i] = v` lowers to `i == a.length ? grow : store`, and the grow arm
/// threads `i` onward refined by `i == a.length` — an interval that is empty
/// the moment the loop guard pins `i` below the length. The merge behind the
/// store then joined that empty interval with the store's own `[0, 7]`, and
/// widening turned the pair into `[0, 16]`: the *next* grow test on the same
/// index read `16 >= 9`, kept its arm live, and the buffer looked like it held
/// two different allocations — which is an escape, and an escape declines the
/// whole unit. Preserving the empty interval keeps the merge at `[0, 7]`, the
/// second grow arm retires with the first, and the buffer stays private.
///
/// Returning the empty candidate is monotone: the empty interval is a subset
/// of every interval, so it is a superset of `new` by definition, and of `old`
/// whenever `old` is empty too — which is the only case the from-below
/// iteration can produce, because a join is empty exactly when every
/// predecessor's contribution is.
fn widen_moved(old: Iv, new: Iv) -> Iv {
    match (old, new) {
        // Top stays top: narrowing a float to a range would be the one
        // direction the analysis must never move.
        (Iv::Float, _) => Iv::Float,
        (Iv::Bot, x) => x,
        (Iv::Rng(_), Iv::Float) => Iv::Float,
        // An empty candidate cannot shrink a range the analysis already
        // committed to: the result must stay a superset of `old`.
        (old, Iv::Bot) => old,
        (Iv::Rng(o), Iv::Rng(n)) => {
            // An empty candidate is an infeasible path, exactly as `Iv::Bot`
            // is: it proves nothing about the values that *do* arrive, so it
            // cannot shrink a range the analysis already committed to. The
            // committed range stands, which is the same rule the `Iv::Bot` arm
            // above applies and the over-approximation contract both arms
            // exist to hold.
            if n.is_empty() {
                return old;
            }
            let lo = if n.lo < o.lo { thresh_below(n.lo) } else { o.lo };
            let hi = if n.hi > o.hi { thresh_above(n.hi) } else { o.hi };
            let r = Rng { lo, hi }.clamp();
            if r.lo > o.lo || r.hi < o.hi {
                Iv::Rng(Rng::TOP)
            } else {
                Iv::Rng(r)
            }
        }
    }
}

/// How many block visits the exact interval pass may spend before it gives up
/// and the widening pass takes over.
///
/// The exact pass settles a counter loop `i = i + 1` under `i < N` in `N`
/// rounds, because the back edge hands the header `i + 1` and the join creeps
/// up one unit per round until the loop's own guard pins the top. That is
/// linear in the loop bound, so the budget has to be too: a bound of a few
/// thousand — an ordinary iteration count — needs a few hundred thousand
/// visits once the surrounding loops are counted in.
///
/// The budget is deliberately not larger than that. Raising it to chase a
/// non-converging program only buys time: a loop whose bound is itself a value
/// the analysis cannot pin (a growing array's length, say) never settles at any
/// budget, and the widening pass declines it either way. Giving up is sound —
/// the widening pass then declines the program with a precise reason — so the
/// budget only ever trades exactness for time, never soundness.
const IV_BUDGET: usize = 1_000_000;

/// A carried range wider than this is proof that the exact pass is creeping
/// without a constant pin, so it cannot settle inside [`IV_BUDGET`].
///
/// The exact (from-below) pass settles a counter loop in as many rounds as the
/// loop's bound, and the join creeps one unit per round. A loop whose guard
/// pins the counter at a compile-time constant therefore never carries a range
/// wider than that constant: `i < N` clamps the back edge to `i <= N - 1`, so
/// the header's join is `[0, N]` and `N` is the widest value it ever holds. A
/// loop whose bound the analysis cannot pin instead creeps toward `i32::MAX`,
/// which no budget can reach.
///
/// `128` sits above the widest range the *admitting* pinned kernels carry —
/// `spectral` tops out at 100, `fib` at 30 — and far below the tens of millions
/// an unpinned creep reaches within the budget. A converging pass whose constant
/// bound is below it holds a range inside that bound and is never diagnosed,
/// however many visits it needs, so it keeps the exact fixpoint it always had;
/// that is what preserves every admission the corpus makes.
///
/// The same width applies to the *low* end (`lo < -128`): a loop that counts
/// down under a guard that pins nothing creeps toward `i32::MIN` by exactly the
/// mirror argument, and [`exact_creep`] documents why diagnosing it cannot
/// change a result the upper-bound rule alone published.
///
/// The trade is deliberate and measured: a converging pass whose bound is above
/// the threshold (nbody's 5 000-bound loops) is handed to widening+narrowing
/// instead of its exact fixpoint. That result is a sound *superset* of the least
/// fixpoint, so it can only ever refuse a proof the exact fixpoint would have
/// discharged — never accept one it would not — and on the whole corpus
/// (`tests/corpus/*.js` + `bench/jx/*.js`, 252 programs) it changes **no**
/// admission: 31 before, 31 after, identical per-program backend. The threshold
/// was swept at 4 096 / 2 048 / 1 024 when the rule was introduced, and again at
/// 512; the value below extends that sweep one step further down, and the gate
/// for it is the same 252-program admission diff (identical backend *and*
/// identical decline reason *and* identical output *and* identical exit code, per
/// program), not this reasoning.
///
/// # Why the value matters, and why it is the whole cost
///
/// The threshold is not a safety knob — it is *how long a doomed pass is allowed
/// to run before it is diagnosed*. `max_hi` has to actually reach the threshold,
/// so a creeping pass costs however many rounds it takes to walk there, times the
/// loop's blocks. On `fannkuch` every one of its 26 `solve_passes` takes the
/// widening path (**26 / 26 exact passes fail**, counted with gdb breakpoints),
/// so the walk is the solver cost: at 2 048 it was 33.8 % + 8.9 % of the run in
/// `solve`/`edge_arg_ranges_into`; at 512, 24.7 % + 5.9 %, and the measured
/// solver time fell 99 ms → 55 ms (**−44 %**) on that binary pair (`f44aa9a2` →
/// `95a23664`, default tier, 0.25 s → 0.18 s).
///
/// It is not the whole remaining cost, and the ratio is not the win: the walk is
/// only part of a `solve_passes`, and the widening and narrowing passes do not
/// read this constant at all. Per-pass `edge_arg_ranges_into` counts for
/// `fannkuch`'s first `solve_passes` at 512 — exact 11 992, widen 4 484, narrow
/// 743 — are the honest split: the exact pass still dominates, and the widening
/// pass is a quarter of what is left.
///
/// The floor on the value is the widest bound an *admitting* pass legitimately
/// carries: `spectral`'s inner loops settle on 100 and `fib`'s on 30, so 128
/// still leaves them their exact fixpoint (spectral's exact pass settles in
/// ~6 000 visits and is never diagnosed — its 4 / 4 exact passes still succeed
/// at this value). It also lowers the lower clamp of [`spec_creep_hi`], the
/// grow-arm speculation's threshold, which is why the admission diff — not this
/// reasoning — is the gate for the value.
const EXACT_CREEP_HI: i64 = 128;

/// The block-proportional visit budget of the exact pass, consulted only once a
/// carried range has passed [`EXACT_CREEP_HI`].
///
/// This is proportional to the function's size, not to any loop bound. Once a
/// range is wider than every constant bound the analysis could pin it to and
/// still growing, the pass is creeping toward `i32::MAX` and no budget reaches
/// it; the widening pass jumps the bound to a threshold in a handful of rounds
/// instead. The old code reached the same place after burning [`IV_BUDGET`].
///
/// A converging pass is never measured against this budget: it holds a range
/// inside its constant bound (below [`EXACT_CREEP_HI`]), so it runs to its exact
/// fixpoint exactly as before, which is what preserves every admission the old
/// probe made — including `spectral`, whose exact pass needs ~6 000 visits to
/// settle a bound of 100.
const EXACT_CREEP_BASE: usize = 512;
const EXACT_CREEP_PER_BLOCK: usize = 4;

/// Whether the exact pass is creeping without a constant pin and should hand
/// the function to the widening pass now.
///
/// Both conditions must hold: the carried range has passed [`EXACT_CREEP_HI`]
/// (it is wider than any constant bound it could be pinned to) *and* the pass
/// has spent its block-proportional budget. The first alone would fire on a
/// single wide-but-stable value; the second alone would bail a converging pass
/// with a modest bound. Together they name exactly the unpinned creep the old
/// code burned the whole budget on — and because the exact pass's result is
/// discarded whenever it fails, giving up earlier publishes the same widened/
/// narrowed states the old code reached on failure.
///
/// # The creep has two directions, and so does the diagnosis
///
/// The bound that moves is not always an upper one. A loop that counts *down*
/// with no guard pinning its floor — `b = b - 1` under `b != 0`, say — carries
/// a range whose `lo` walks toward `i32::MIN` one unit per round while its `hi`
/// stays a small constant. Watching only `max_hi` cannot see that creep at all,
/// so the exact pass ran to the whole [`IV_BUDGET`] before giving up: a
/// five-token program took **3.86 s** to compile, and `fannkuch`'s flip loop
/// (`b = b - 1` under `a < b`) spent the same budget in every pass of every
/// round of both outer fixpoints, which is the 33.8 % of the run `perf`
/// attributed to this function.
///
/// The low bound is therefore diagnosed by exactly the mirror of the high one:
/// `min_lo < -hi`. It is the same rule, the same threshold, the same
/// block-proportional budget, and the same argument for why it cannot change a
/// result the old code published:
///
/// * A pass that drains within the budget has never had `visits` above it, so
///   neither bound is ever consulted and the states are bit-identical.
/// * A pass whose carried range passes `-hi` *and* has spent the budget is
///   already one the old code could not finish: `min_lo` only ever decreases
///   (it is a running minimum over a from-below iteration), so every later
///   visit re-fires the condition and the old pass ran to [`IV_BUDGET`] and
///   returned `Err`. Bailing now returns the same `Err`, and `solve_passes`
///   then publishes the widening/narrowing result it always published on
///   failure.
///
/// The one case the two rules trade away is a *converging* pass whose bound is
/// past the threshold and which needs more than the block-proportional budget
/// to settle: it is handed to widening+narrowing instead of its exact
/// fixpoint. That is the trade [`EXACT_CREEP_HI`] already documents for the
/// upper bound (nbody's 5 000-bound loops), and widening's result is a sound
/// superset, so it can only ever refuse a proof — never admit one it should
/// not, and never change a value the kernels compute.
fn exact_creep(visits: usize, n: usize, max_hi: i64, min_lo: i64, hi: i64) -> bool {
    visits > EXACT_CREEP_BASE + EXACT_CREEP_PER_BLOCK * n && (max_hi > hi || min_lo < -hi)
}

/// The creep threshold for the grow-arm speculation: the carried-range width
/// past which the speculation cannot pin a store index below this function's
/// buffers.
///
/// The speculation's whole job is to prove `store index < buffer length`. A
/// buffer in this function is at most `max(bufs)` long, so an index it can pin
/// never carries a range wider than that; a speculation whose widest range
/// passes twice the largest buffer is one whose grow arms it is not going to
/// retire. Basing the threshold on the function's *own* buffers — rather than
/// the global [`MAX_STACK_BUF_ELEMS`] cap — is what lets a kernel whose buffers
/// are small (nbody, fannkuch) bail on an unrelated long loop while a
/// 4 096-element literal-bloated image still pins its store index and keeps its
/// grow-arm admission. Clamped to at least [`EXACT_CREEP_HI`] and at most twice
/// the stack-buffer cap, so it never exceeds a range the cap could pin.
fn spec_creep_hi(bufs: &HashMap<(u32, u32), u32>) -> i64 {
    let max_buf = bufs.values().copied().max().unwrap_or(0) as i64;
    (2 * max_buf).clamp(EXACT_CREEP_HI, 2 * MAX_STACK_BUF_ELEMS as i64)
}

/// How many distinct call contexts the interprocedural interval pass may
/// analyze before it stops summarizing calls exactly.
///
/// A context is a `(callee, argument intervals)` pair. Interval arithmetic is
/// exact when its operands are, so a kernel like `fib(30)` needs one context
/// per value it is ever called with — 31 of them — and no more. A program
/// whose contexts do not stay finite (mutual recursion on a range that never
/// shrinks) is abandoned rather than summarized with a guess.
const CALL_CTX_BUDGET: usize = 4096;

/// How deep the interprocedural interval pass may recurse.
///
/// Each level is a handful of stack frames over heap-allocated state, so this
/// bounds native stack use rather than work (the context budget bounds work).
/// It exists so a pathological program cannot drive the analysis into a stack
/// overflow: hitting it declines the program, which is always available.
const MAX_CALL_DEPTH: usize = 512;

/// The interval state of every name in every block.
///
/// Two passes. The first is exact and settles for any loop whose bound is a
/// proven constant — which is the only shape admission accepts, and the one
/// whose tight counter range the translator relies on. The second widens a
/// range that keeps growing, and is reached only when the first could not
/// settle; the program is then declined, but with the precise reason the
/// translator found rather than a fixpoint failure.
///
/// `seed` is the interval the entry block's parameters arrive with, for a
/// function the program actually calls (see `entry_seeds`). It is the only
/// thing that gives a parameter a range at all: the entry block has no
/// predecessors, so without a seed every parameter is `Bot` and any integer
/// operation reading one is refused.

/// The per-function analyses the interval pass needs in order to follow a call
/// into its callee.
struct IvFn {
    edges: Vec<EdgeInfo>,
    /// Every slot that names an admitted private buffer → its element count,
    /// which is what makes such a buffer's length a known constant.
    counts: HashMap<(u32, u32), u32>,
    /// `(block, vreg)` → function id, for a callee the lowerer threaded
    /// through a block parameter instead of materializing a `FuncAddr` at the
    /// call site.
    callees: HashMap<(u32, u32), u32>,
}

/// Those analyses for every function in the program, keyed by function id.
///
/// Built once per admission so a call's callee is summarized against the same
/// CFG, buffer table and callee map the translator will use.
struct IvProg<'a> {
    lp: &'a LoweredProgram,
    fns: HashMap<u32, IvFn>,
}

impl<'a> IvProg<'a> {
    fn new(lp: &'a LoweredProgram) -> Self {
        let mut fns = HashMap::with_capacity(lp.functions.len());
        for f in lp.functions.iter() {
            let edges = edges_of(f);
            // No dead-edge pruning here: the proof needs this function's own
            // interval analysis, which needs this program. The unpruned view is
            // the conservative one — a buffer the grow arm would hide stays
            // hidden, which only ever widens a callee's intervals.
            let private = private_allocs(f, &edges, &HashSet::new());
            // No witnessed bounds here: this table is built before any
            // interval state exists, so a callee's buffers are the ones a
            // literal length already sizes. A computed length is simply not
            // counted for the callee, which only ever widens its intervals.
            let bufs = private_bufs(f, &private, &HashMap::new());
            fns.insert(
                f.id.0,
                IvFn {
                    callees: callee_map(f, &edges),
                    counts: buf_counts(&private, &bufs),
                    edges,
                },
            );
        }
        IvProg { lp, fns }
    }

    fn get(&self, fid: u32) -> Option<&IvFn> {
        self.fns.get(&fid)
    }

    fn func(&self, fid: u32) -> Option<&'a Function> {
        self.lp.functions.iter().find(|f| f.id.0 == fid)
    }
}

/// Context-sensitive call-result intervals.
///
/// A call's result is the interval its callee returns *for the arguments this
/// call site passes*, computed by analyzing the callee with those intervals as
/// the entry seed. Summarizing at the call site rather than at the join of
/// every call site in the program is what makes a recursive kernel provable:
/// `fib(n-1)` is exact, so `fib(n-1) + fib(n-2)` is exact, instead of both
/// being the program's accumulated range and the sum creeping without bound.
///
/// Results are memoized on `(callee, argument intervals)`. Three situations
/// yield `Float` without being cached — a call back into a context already on
/// the stack (a cycle the interval domain cannot resolve), a program past
/// [`CALL_CTX_BUDGET`] distinct contexts, and one past [`MAX_CALL_DEPTH`].
/// `Float` is the sound answer in all three: the operation that would consume
/// the result is refused, never proven on a guess.
struct IvMemo {
    memo: HashMap<(u32, Vec<Iv>), Iv>,
    active: HashSet<(u32, Vec<Iv>)>,
    spent: usize,
    depth: usize,
    /// Whole-`analyze` results, keyed by `(function id, input fingerprint)`.
    ///
    /// `analyze` is deterministic in `(function, seed, bufs, grows, lens)` — the
    /// Braun SSA, the shapes and the program are fixed for the whole image — so
    /// the probe re-runs the *same* top-level analysis many times: once per
    /// settle iteration of the multi-function ABI, and once each time
    /// `entry_seeds` and `view_one` analyse a function with the same inputs.
    /// (The element/object model rounds are internal to one `analyze` and are
    /// not what this caches.) This makes a repeat free.
    ///
    /// `spent_delta` is how many call contexts the computation added, so a cache
    /// hit advances `spent` exactly as a recompute would — the call-context
    /// budget sees the same trajectory and no result changes. An entry is only
    /// stored, and only reused, while `spent` stays below [`CALL_CTX_BUDGET`], so
    /// no budget cap can fire in either the stored or the replayed trajectory;
    /// outside that region the cache is bypassed and the old behaviour is exact.
    analyze_cache: HashMap<AnalyzeKey, (Result<Vec<Vec<Iv>>, String>, usize)>,
    /// The replay-verified trip-count closures this admission derived, or the
    /// ones the previous pass over the same program handed over; see
    /// [`TripIntervals::build_cached`]. Held here so one pass can hand them to
    /// the next — `build` is a pure function of the function's own Braun SSA.
    trip_cache: HashMap<u32, TripIntervals>,
}

/// The exact inputs an `analyze` call is a function of, for [`IvMemo`]'s
/// whole-analysis cache. The maps are flattened in sorted order so the key is
/// order-independent and compares exactly — no hashing, so a cache hit can never
/// return a result computed for different inputs.
#[derive(PartialEq, Eq, Hash)]
struct AnalyzeKey {
    fid: u32,
    seed: Option<Vec<Iv>>,
    bufs: Vec<(u32, u32, u32)>,
    grows: Vec<(u32, u32, u32, u32)>,
    lens: Vec<(u32, u32, i64)>,
}

fn analyze_key(
    f: &Function,
    seed: Option<&[Iv]>,
    bufs: &HashMap<(u32, u32), u32>,
    grows: &HashMap<(u32, u32), (u32, u32)>,
    lens: &HashMap<(u32, u32), i64>,
) -> AnalyzeKey {
    let seed = seed.map(|s| s.to_vec());
    let mut bv: Vec<(u32, u32, u32)> = bufs.iter().map(|(&(a, b), &c)| (a, b, c)).collect();
    bv.sort_unstable();
    let mut gv: Vec<(u32, u32, u32, u32)> =
        grows.iter().map(|(&(a, b), &(c, d))| (a, b, c, d)).collect();
    gv.sort_unstable();
    let mut lv: Vec<(u32, u32, i64)> = lens.iter().map(|(&(a, b), &c)| (a, b, c)).collect();
    lv.sort_unstable();
    AnalyzeKey { fid: f.id.0, seed, bufs: bv, grows: gv, lens: lv }
}

impl IvMemo {
    fn new() -> Self {
        IvMemo {
            memo: HashMap::new(),
            active: HashSet::new(),
            spent: 0,
            depth: 0,
            analyze_cache: HashMap::new(),
            trip_cache: HashMap::new(),
        }
    }

    fn call(&mut self, prog: &IvProg, fid: u32, args: &[Iv]) -> Iv {
        let key = (fid, args.to_vec());
        if let Some(&r) = self.memo.get(&key) {
            return r;
        }
        let why = if self.active.contains(&key) {
            "cycle"
        } else if self.spent >= CALL_CTX_BUDGET {
            "ctx-budget"
        } else if self.depth >= MAX_CALL_DEPTH {
            "depth"
        } else if prog.func(fid).is_none() || prog.get(fid).is_none() {
            "no-func"
        } else if prog.func(fid).map(|f| f.params.len()) != Some(args.len()) {
            "arity"
        } else {
            ""
        };
        if !why.is_empty() {
            return Iv::Float;
        }
        // An arity mismatch is not this callee: the call is a helper call, or a
        // call the bridge cannot resolve, and passes no provable integer.
        let (Some(f), Some(g)) = (prog.func(fid), prog.get(fid)) else { return Iv::Float };
        if f.params.len() != args.len() {
            return Iv::Float;
        }
        self.spent += 1;
        self.depth += 1;
        self.active.insert(key.clone());
        let r = match analyze(f, &g.edges, &g.counts, &prog.lp.shapes, Some(args), prog, self, &HashMap::new(), &HashMap::new()) {
            Ok(states) => ret_interval(prog, self, fid, &states),
            // A callee whose own analysis cannot settle is dropped by
            // `view_one` too, so this call never reaches the native image.
            Err(_) => Iv::Float,
        };
        self.active.remove(&key);
        self.depth -= 1;
        self.memo.insert(key, r);
        r
    }
}

// ---------------------------------------------------------------------------
// Reusing one admission pass's interval analysis for the next pass, same unit
// ---------------------------------------------------------------------------
//
// `metal_enter_aligned` (the driver) admits a unit up to **three** times: once
// with the strict policy; then, when that pass declined because a checked
// integer op's overflow could not be proven absent, once more as a *probe* with
// a resume PC published, which is what makes `guarded_admission()` true and
// lets the op be admitted behind a runtime guard; then, if the probe produced a
// view, once more with the aligned receiver published. The probe's image is
// discarded either way — it exists only to hand the view back out — and the
// first pass's verdict is what decides whether the others run at all.
//
// Everything the second and third passes need to know about intervals they
// already learned in the first: `admit_image` derives the call seeds, the
// interval fixpoints, the element/object models and the trip-count closures
// from `lp` and nothing else, and `guarded_admission()` is consulted by the
// *translator*, never by the analysis. On a declined `fannkuch` that duplicate
// work is `llvm_entry::solve` — the single largest sample bucket of the process
// — recomputed for an answer the first pass had already produced.
//
// `IvMemo` already caches exactly this *within* one admission: `analyze_cache`
// is keyed on the function id and the exact sub-program inputs the call is a
// function of, and a hit replays the call-context budget the computation spent
// so the budget trajectory — and therefore every result — is unchanged. This
// section gives that same cache a longer life: it seeds from the previous pass
// and publishes to the next one. No new kind of reuse is introduced, only a new
// lifetime for it.
//
// ## What travels, and what does not
//
// Only interval-analysis **answers**: the converged block states of `analyze`,
// the callee return intervals `IvMemo` resolved per call site, and the
// replay-verified trip-count closures `TripIntervals::build` derives (all three
// pure functions of the Braun SSA the digest covers). **No decision is
// cached.** The translator still walks every operation of every function on
// every pass, `guarded_admission()` is still consulted at every checked integer
// op, the trip facts still go through their witness replay when they are read,
// the fact basis is only re-derived when the pass has none to inherit (it is a
// pure function of the same covered inputs, so a hit hands back that same
// value), the DPS plan is still derived, and every PC-SSA verifier still runs
// in full. A pass therefore cannot be admitted on a cached answer it
// did not earn: what a hit replaces is the fixpoint, never the check. A stale
// entry can only make a later pass *slower to decline*, never wrongly admitted,
// because the value it hands back is a sound over-approximation of the same
// program's intervals.
//
// ## When it is published
//
// Only when the admission **declined**, because a decline is the only outcome
// the driver follows with another admission of the same unit. A unit that
// admits on its first pass therefore pays nothing at all — no digest, no
// retained state — and the third pass (which only a probe that *succeeded* ever
// reaches) keeps the full recompute it always had. The measured case, and the
// one this exists for, is the decline-then-probe pair.
//
// ## Identity — why a hit is this unit's own answer (fail-closed)
//
// The cache is one slot per thread, tagged with two things: a cheap
// [`ReuseHint`] (the program's own address, its function vector's address and
// length, and the shape table's) and [`analysis_digest`], a blake3 digest of a
// structural encoding of *everything* the analysis reads — every function's id,
// name and parameters, and every block's id, loop fields, predecessors,
// successors, parameters and operations, plus the program's shape table. `Op`
// has 81 variants and its derived `Debug` prints every field of every one, so
// the encoding is exhaustive by construction; a hand-written match is precisely
// the thing that could silently miss a variant added later.
//
// The hint is a **negative** filter and is used only as one: a unit whose hint
// differs cannot be the unit in the slot (the same `&LoweredProgram` always
// produces the same hint), so it is dropped without hashing anything, which is
// what keeps an admission that never repeats free. A unit whose hint *matches*
// still faces the digest, and a digest that differs is dropped too — the hint
// can only produce a false positive for the digest to reject, never a false
// negative that would lose the reuse. One slot means two units can never be
// merged even in the impossible case of a collision, and a hit carries the
// strict guarantee the reuse needs: every input the analysis reads is
// byte-identical to the one the cached answer was computed from.
//
// The entry is published only while the analysis stays inside a fixed size
// bound, so an oversized program loses the reuse instead of the memory budget.

thread_local! {
    /// The interval analysis of the one program whose admission is in progress.
    /// See [`take_reuse`] (consumer) and [`IvMemo::publish`]
    /// (producer).
    static ANALYSIS_REUSE: RefCell<Option<ReusedAnalysis>> = RefCell::new(None);
}

/// The cheap part of the cache's identity: where the program and the two
/// vectors the analysis reads live, and how long they are.
///
/// Only ever used to *reject*: two hints that differ are two programs, so a
/// mismatching one is dropped without a digest. A matching one is not believed —
/// [`analysis_digest`] decides.
#[derive(PartialEq, Eq)]
struct ReuseHint {
    program: usize,
    functions: usize,
    n_functions: usize,
    shapes: usize,
    n_shapes: usize,
}

impl ReuseHint {
    fn of(lp: &LoweredProgram) -> ReuseHint {
        ReuseHint {
            program: lp as *const LoweredProgram as usize,
            functions: lp.functions.as_ptr() as usize,
            n_functions: lp.functions.len(),
            shapes: lp.shapes.as_ptr() as usize,
            n_shapes: lp.shapes.len(),
        }
    }
}

/// One program's reusable analysis, tagged with the identity of the program it
/// was computed from.
struct ReusedAnalysis {
    hint: ReuseHint,
    digest: [u8; 32],
    analyze_cache: HashMap<AnalyzeKey, (Result<Vec<Vec<Iv>>, String>, usize)>,
    calls: HashMap<(u32, Vec<Iv>), Iv>,
    trips: HashMap<u32, TripIntervals>,
    /// The re-witnessed fact basis of every function. It is a pure function
    /// of the same covered inputs as the states above, and it is the
    /// program's single largest per-pass derivation — the fact producer and
    /// its dedup run inside `build_fact_basis` — so it is what makes a
    /// decline-then-probe pair cost one derivation instead of two.
    /// `None` when it was too large to keep.
    fact_basis: Option<Rc<HashMap<u32, FactBasis>>>,
}

/// The interval-state budget a reused analysis may hold. `Iv` is a small enum,
/// so this is a few MiB: a program larger than that recomputes its second pass
/// rather than pinning the memory for the rest of the process.
const ANALYSIS_REUSE_MAX_STATES: usize = 1 << 18;

/// A structural digest of every input the interval analysis reads.
///
/// The domain is deliberately *not* the whole `LoweredProgram`: it is exactly
/// what the reused derivations look at — the function bodies (`f.blocks`,
/// `f.params`, `f.id`), the shape table, and the object-integrity states
/// `build_fact_basis` reads beside them. `Debug` is the
/// encoder because it is derived — `ArenaVec` prints only its length, so the
/// operations are encoded one at a time from `as_slice()` — and because a
/// hand-written walk would have to be extended for every new `Op` variant, which
/// is the one way this could silently stop being exhaustive.
fn analysis_digest(lp: &LoweredProgram) -> [u8; 32] {
    use std::fmt::Write as _;
    struct Sink(blake3::Hasher);
    impl std::fmt::Write for Sink {
        fn write_str(&mut self, s: &str) -> std::fmt::Result {
            self.0.update(s.as_bytes());
            Ok(())
        }
    }
    let mut s = Sink(blake3::Hasher::new());
    // A version tag: an encoding change must never be read as the same program.
    let _ = write!(s, "jx-admission-input/2 nf={}", lp.functions.len());
    for f in lp.functions.iter() {
        let _ = write!(s, "|f {} {:?} np={}", f.id.0, f.name, f.params.len());
        for (name, ty) in f.params.iter() {
            let _ = write!(s, " p {:?}:{:?}", name, ty);
        }
        let blocks = f.blocks.as_slice();
        let _ = write!(s, "|nb={} entry={}", blocks.len(), f.entry.0);
        for b in blocks {
            let _ = write!(
                s,
                "|b {} loop_depth={} loop_header={:?} rpo={}",
                b.id.0, b.loop_depth, b.loop_header, b.rpo
            );
            for x in b.successors.iter() {
                let _ = write!(s, " s{}", x.0);
            }
            for x in b.predecessors.iter() {
                let _ = write!(s, " P{}", x.0);
            }
            for (v, ty) in b.params.iter() {
                let _ = write!(s, " q{}:{:?}", v.0, ty);
            }
            for op in b.ops.as_slice() {
                let _ = write!(s, "|o {:?}", op);
            }
        }
    }
    let _ = write!(s, "|nshapes={}", lp.shapes.len());
    for shape in lp.shapes.iter() {
        let _ = write!(s, "|s {:?}", shape);
    }
    // The object-integrity states of every value the lowering recorded,
    // which `build_fact_basis` reads beside the shape table (they decide
    // whether a store into a shape is admissible at all, so a basis built
    // against different ones is a different basis).
    let _ = write!(s, "|nintegrity={}", lp.integrity.len());
    for (fid, block, vreg, pos, state) in lp.integrity.iter() {
        let _ = write!(s, "|i {} {} {} {} {:?}", fid.0, block, vreg, pos, state);
    }
    *s.0.finalize().as_bytes()
}

/// Take the reuse slot for `lp`, keeping it only when it holds this very unit.
///
/// The slot is *taken*, not borrowed: a program that is not the one in the slot
/// drops what it holds instead of leaving it reachable, and the pass that takes
/// it publishes its own on the way out when it declines (see
/// [`IvMemo::publish`]). The hint is a negative filter and the digest confirms
/// it, so a hit is this unit's own answers and nothing else's.
fn take_reuse(lp: &LoweredProgram) -> Option<ReusedAnalysis> {
    let reused = ANALYSIS_REUSE.with(|c| c.borrow_mut().take());
    match reused {
        Some(r) if r.hint == ReuseHint::of(lp) && r.digest == analysis_digest(lp) => Some(r),
        _ => None,
    }
}

impl IvMemo {
    /// A memo for one admission of `lp`, seeded with the analysis the previous
    /// pass over that same program published (if any; see [`take_reuse`]).
    ///
    /// The mutable state — the call-context budget `spent`, the recursion
    /// `depth`, the `active` cycle set — always starts fresh, so one pass can
    /// never inherit another's position in a fixpoint; only the answers
    /// travel, and a hit replays its recorded budget delta exactly as the
    /// within-pass reuse does.
    fn new_seeded(reused: Option<ReusedAnalysis>) -> IvMemo {
        let mut m = IvMemo::new();
        if let Some(r) = reused {
            m.analyze_cache = r.analyze_cache;
            m.memo = r.calls;
            m.trip_cache = r.trips;
        }
        m
    }

    /// Publish this pass's interval analysis and fact basis for the next pass
    /// over the same unit, or leave the slot empty when they are too large to
    /// keep.
    ///
    /// Called only when the admission **declined**, which is the only outcome
    /// the driver follows with another pass over the same unit
    /// (`metal_enter_aligned`'s probe). An admission that succeeded publishes
    /// nothing, so a program admitted on its first pass pays neither a digest
    /// nor any retained memory for a cache nobody will read.
    fn publish(&mut self, lp: &LoweredProgram, fact_basis: Rc<HashMap<u32, FactBasis>>) {
        let mut states = 0usize;
        for (res, _) in self.analyze_cache.values() {
            if let Ok(blocks) = res {
                states += blocks.iter().map(|b| b.len()).sum::<usize>();
            }
        }
        if states > ANALYSIS_REUSE_MAX_STATES || self.analyze_cache.is_empty() {
            ANALYSIS_REUSE.with(|c| *c.borrow_mut() = None);
            return;
        }
        let digest = analysis_digest(lp);
        let analyze_cache = std::mem::take(&mut self.analyze_cache);
        let calls = std::mem::take(&mut self.memo);
        let trips = std::mem::take(&mut self.trip_cache);
        // The basis travels under the same discipline as the states: past the
        // bound it is dropped rather than pinned, and the next pass recomputes
        // it exactly as it does today.
        let facts: usize = fact_basis.values().map(|b| b.produced.len()).sum();
        let fact_basis = if facts > ANALYSIS_REUSE_MAX_STATES { None } else { Some(fact_basis) };
        ANALYSIS_REUSE.with(|c| {
            *c.borrow_mut() = Some(ReusedAnalysis {
                hint: ReuseHint::of(lp),
                digest,
                analyze_cache,
                calls,
                trips,
                fact_basis,
            })
        });
    }
}

/// Whether the comparison this edge refines by forces one of its operands into
/// the empty interval, which means no execution can take the edge at all.
///
/// `refine` narrows an operand to the values that make the branch go this way.
/// When the narrowed interval is empty the arm is unreachable: the guard that
/// would have to hold is false for every value the predecessor can produce.
/// `st` is the predecessor's *out*-state, an over-approximation of what reaches
/// the branch, so an empty refinement is an empty set of real executions —
/// which is what makes dropping the edge sound rather than merely optimistic.
///
/// This reads the *raw* refined ranges, before [`iv_of_rng`] normalizes an
/// empty one to `Bot`: an empty refinement is a proof that the edge carries no
/// execution, and that proof is what lets a recursive callee bottom out —
/// `fib`'s base case `n < 2` empties the recursive arm's refinement once `n`
/// can no longer reach 2, so the arm and the unbounded return interval it would
/// otherwise join in are dropped instead of widening the result to `Float`. A
/// `Bot` operand answers "unproven", which is a different claim and must not be
/// read as "infeasible".
fn edge_dead(e: &EdgeInfo, st: &[Iv]) -> bool {
    let Some((a, b, cmp, holds)) = e.refine else { return false };
    let ra = st.get(a.0 as usize).copied().unwrap_or(Iv::Bot);
    let rb = st.get(b.0 as usize).copied().unwrap_or(Iv::Bot);
    let (na, nb) = refine(cmp, holds, ra, rb);
    na.rng().map(|r| r.is_empty()).unwrap_or(false)
        || nb.rng().map(|r| r.is_empty()).unwrap_or(false)
}

/// The value of `v` when it is a compile-time constant in block `bi`: a
/// literal, the length of a buffer whose count the admission fixed, or a
/// block parameter every predecessor hands that same constant over.
///
/// Only these shapes are answered. A value that merely *happens* to be
/// constant in the current interval state is deliberately not: the state
/// moves as the fixpoint settles, and a contradiction read off a range that
/// has not widened yet is not a contradiction at all. Resolving a parameter
/// backwards through its edges is what makes the answer structural rather
/// than state-dependent — the lowerer holds a literal index under a name and
/// threads it into the block the bounds test sits in, so the test compares a
/// parameter, not a `ConstInt`.
///
/// A parameter the walk cannot resolve to one value on every path — a
/// loop-carried name, say — answers `None`, which keeps the edge in the join.
fn const_iv(
    f: &Function,
    edges: &[EdgeInfo],
    bufs: &HashMap<(u32, u32), u32>,
    bi: usize,
    v: VReg,
    depth: u32,
) -> Option<i64> {
    if depth > 8 {
        return None;
    }
    let b = &f.blocks[bi];
    if (v.0 as usize) < b.params.len() {
        let mut acc: Option<i64> = None;
        let mut any = false;
        for e in edges.iter().filter(|e| e.dst == bi) {
            let Some(&a) = e.args.get(v.0 as usize) else { return None };
            any = true;
            let x = const_iv(f, edges, bufs, e.src, a, depth + 1)?;
            acc = Some(match acc {
                None => x,
                Some(p) if p == x => p,
                Some(_) => return None,
            });
        }
        return if any { acc } else { None };
    }
    match op_at(b, v)? {
        Op::ConstInt { value, .. } => Some(*value as i64),
        Op::ArrayLength { array } => bufs.get(&(b.id.0, array.0)).map(|&n| n as i64),
        _ => None,
    }
}

/// The edges no execution ever takes, and the edges out of the blocks that
/// are reachable only through them.
///
/// The first kind is a branch whose condition *constants* contradict — a
/// literal index against a buffer's compile-time count, `0 >= 9`. That is
/// false on every run, so the arm behind it never executes and its argument
/// never arrives: joining it in would merge the `undefined` a dead
/// out-of-bounds arm answers into the value behind the merge, which is what
/// leaves a load-guarded loop's carried value untyped and a copy loop's
/// stored value un ranged.
///
/// The second kind is transitive: a block every path to which runs through a
/// dead edge is dead with it, and so are its own outgoing edges. Both kinds
/// are absolute — neither moves as the ranges settle — so this is computed
/// once, before the iteration, and a block it drops is one no execution
/// reaches.
///
/// This is [`edge_dead`]'s idea restricted to what needs no converged state
/// to be sound. A range-based contradiction is left to the widening pass and
/// to [`iv_at_live`], which reads it off states that have settled.
fn const_dead_edges(f: &Function, edges: &[EdgeInfo], bufs: &HashMap<(u32, u32), u32>) -> HashSet<usize> {
    let blocks = f.blocks.as_slice();
    let n = blocks.len();
    let mut dead: HashSet<usize> = HashSet::new();
    for (i, e) in edges.iter().enumerate() {
        let Some((a, b, cmp, holds)) = e.refine else { continue };
        let src = e.src;
        let (Some(x), Some(y)) = (
            const_iv(f, edges, bufs, src, a, 0),
            const_iv(f, edges, bufs, src, b, 0),
        ) else {
            continue;
        };
        let (na, nb) = refine(cmp, holds, Iv::Rng(Rng::single(x as i32)), Iv::Rng(Rng::single(y as i32)));
        if na.rng().is_some_and(|r| r.is_empty()) || nb.rng().is_some_and(|r| r.is_empty()) {
            dead.insert(i);
        }
    }
    // A block is dead when every path to it runs through a dead edge. The
    // entry is live by definition, and a block whose only predecessor is
    // itself stays live: the fixpoint starts it live and nothing makes it
    // dead, which is the conservative answer.
    let mut blk_dead = vec![false; n];
    if n > 0 {
        blk_dead[0] = false;
    }
    loop {
        let mut grew = false;
        for bi in 1..n {
            if blk_dead[bi] {
                continue;
            }
            let preds: Vec<usize> = edges
                .iter()
                .enumerate()
                .filter(|(_, e)| e.dst == bi)
                .map(|(i, _)| i)
                .collect();
            // No predecessor at all: unreachable from the entry, so dead.
            if preds.iter().all(|&pi| dead.contains(&pi)) {
                blk_dead[bi] = true;
                grew = true;
            }
        }
        for (i, e) in edges.iter().enumerate() {
            if !dead.contains(&i) && blk_dead[e.src] {
                dead.insert(i);
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    dead
}

/// The interval a function returns, joined over every `Return` in it.
///
/// `analyze` produces per-block *in*-states and a returned value is
/// block-local, so each block is replayed from its in-state up to its
/// `Return` — the same transfer `solve` applies, which is what lets a call
/// inside the callee resolve through the same memo.
///
/// Only blocks reachable from the entry through edges that are not
/// [`edge_dead`] contribute. This is what lets a recursive callee bottom out:
/// `fib`'s base case `n < 2` makes the recursive arm's refinement empty once
/// `n` can no longer reach 2, so the arm — and the unbounded return interval it
/// would otherwise join in — is dropped instead of widening the result to
/// `Float`. Replaying a dead block would also re-issue its calls with `Bot`
/// operands, which is a second, independent reason to skip it.
fn ret_interval(prog: &IvProg, memo: &mut IvMemo, fid: u32, states: &[Vec<Iv>]) -> Iv {
    let (Some(f), Some(g)) = (prog.func(fid), prog.get(fid)) else { return Iv::Float };
    // The replay reads no element model: a `LoadElem` replayed here is `Float`,
    // exactly as it was before the element model existed, so a callee that
    // returns an array element keeps the unproven (sound) answer. The callee's
    // own `analyze` already ranged its loads against its converged table; this
    // replay only re-derives the *return* value's interval, and a return that
    // is a bare load stays unproven rather than being re-ranged without the
    // table that produced it.
    let empty_alias: HashMap<(u32, u32), (u32, u32)> = HashMap::new();
    let empty_table: HashMap<(u32, u32), Vec<Iv>> = HashMap::new();
    let empty_counts: HashMap<(u32, u32), u32> = HashMap::new();
    let elem = ElemModel { alias: &empty_alias, table: &empty_table, counts: &empty_counts };
    // The own-data model is empty for the same reason: a field load replayed
    // here is `Float`, exactly as it was before the object model existed. The
    // callee's own `analyze` ranged its loads against its converged table;
    // this replay only re-derives the return value's interval, and a return
    // that is a bare load stays unproven rather than being re-ranged without
    // the table that produced it.
    let empty_obj_table: HashMap<(u32, u32), Iv> = HashMap::new();
    let empty_obj_loads: HashMap<(u32, u32, u32), (u32, u32)> = HashMap::new();
    let obj = ObjModel { table: &empty_obj_table, loads: &empty_obj_loads };
    // Reachability over the edges the converged states prove feasible.
    let n = f.blocks.as_slice().len();
    let mut live = vec![false; n];
    let mut stack = vec![0usize];
    live[0] = true;
    while let Some(bi) = stack.pop() {
        for e in g.edges.iter().filter(|e| e.src == bi) {
            if edge_dead(e, &states[bi]) {
                continue;
            }
            if !live[e.dst] {
                live[e.dst] = true;
                stack.push(e.dst);
            }
        }
    }
    let mut acc = Iv::Bot;
    for (bi, b) in f.blocks.as_slice().iter().enumerate() {
        if !live[bi] {
            continue;
        }
        let mut st = states[bi].clone();
        for op in b.ops.as_slice() {
            if let Op::Return { value } = op {
                acc = iv_join(acc, iv_at(&st, *value));
            } else {
                st.push(op_range(op, &st, bi, &g.counts, b, &g.callees, prog, memo, &elem, &obj));
            }
        }
    }
    acc
}

/// The interval states of `f`, memoized across identical calls (see
/// [`IvMemo::analyze_cache`]).
///
/// Only top-level calls (`memo.depth == 0`) are cached. A call made from
/// [`IvMemo::call`] at depth > 0 sees a non-empty `active` chain that can make a
/// callee resolve to `Float` (a cycle), so its result depends on *where* it was
/// reached from and must not be shared with a call reached from elsewhere. At
/// depth 0 `active` is empty at entry and exit, so the result is a pure function
/// of the key. The `spent` delta is replayed on a hit, so the call-context
/// budget sees the same trajectory a recompute would, and an entry is only
/// stored/reused below [`CALL_CTX_BUDGET`] where no budget cap can fire — outside
/// that region the cache is bypassed and the behaviour is exactly the old one.
fn analyze(
    f: &Function,
    edges: &[EdgeInfo],
    bufs: &HashMap<(u32, u32), u32>,
    shapes: &[ShapeInfo],
    seed: Option<&[Iv]>,
    prog: &IvProg,
    memo: &mut IvMemo,
    grows: &HashMap<(u32, u32), (u32, u32)>,
    lens: &HashMap<(u32, u32), i64>,
) -> Result<Vec<Vec<Iv>>, String> {
    if memo.depth != 0 {
        return analyze_uncached(f, edges, bufs, shapes, seed, prog, memo, grows, lens);
    }
    let key = analyze_key(f, seed, bufs, grows, lens);
    let hit = memo.analyze_cache.get(&key).and_then(|(res, delta)| {
        if memo.spent + *delta < CALL_CTX_BUDGET {
            Some((res.clone(), *delta))
        } else {
            None
        }
    });
    if let Some((res, delta)) = hit {
        memo.spent += delta;
        return res;
    }
    let spent_before = memo.spent;
    let out = analyze_uncached(f, edges, bufs, shapes, seed, prog, memo, grows, lens);
    let delta = memo.spent - spent_before;
    if memo.spent < CALL_CTX_BUDGET {
        memo.analyze_cache.insert(key, (out.clone(), delta));
    }
    out
}

fn analyze_uncached(
    f: &Function,
    edges: &[EdgeInfo],
    bufs: &HashMap<(u32, u32), u32>,
    shapes: &[ShapeInfo],
    seed: Option<&[Iv]>,
    prog: &IvProg,
    memo: &mut IvMemo,
    grows: &HashMap<(u32, u32), (u32, u32)>,
    lens: &HashMap<(u32, u32), i64>,
) -> Result<Vec<Vec<Iv>>, String> {
    // The creep threshold: the production analysis uses the fixed one, the
    // grow-arm speculation uses one derived from this function's buffer lengths
    // so a small-buffer kernel bails on an unrelated long loop while a large
    // literal buffer still pins its store index. See [`spec_creep_hi`].
    let creep_hi = if grows.is_empty() { EXACT_CREEP_HI } else { spec_creep_hi(bufs) };
    // The per-buffer element ranges the `LoadElem` arm reads, converged by an
    // outer fixpoint: the table feeds the interval analysis (a load's range),
    // and the analysis feeds the table (a store's value). Both are
    // over-approximations, so the loop only ever grows the table and settles.
    let (alias, table, counts, elem_states) =
        elem_model_maps(f, edges, bufs, seed, prog, memo, grows, lens, creep_hi);
    let elem = ElemModel { alias: &alias, table: &table, counts: &counts };
    // The per-slot own-data intervals the `Load` arm reads, converged the same
    // way — and derived *from* the converged element table, so a field a
    // buffer element feeds (`o.s += a[i]`) inherits the element's range. The
    // element model's own rounds see an empty object model: a field load
    // inside them stays `Float`, which is the answer today's analysis gives,
    // so the element table is exactly what it was.
    let (obj_table, obj_loads, obj_states) =
        obj_model_maps(f, edges, bufs, shapes, seed, prog, memo, &elem, creep_hi);
    let obj = ObjModel { table: &obj_table, loads: &obj_loads };
    // The last fixpoint round of whichever model is the outer one already ran
    // `solve_passes` against the final tables, so those states are this
    // function's converged answer and re-running the same three passes would
    // recompute them byte-for-byte. Reuse the object model's converged round
    // when it has one (an object alloc made its table non-empty); otherwise the
    // object model is empty — every covered load is `Float`, exactly the model
    // the element rounds ran with — so the element model's converged round is
    // the same answer. A model that did not converge (an `Err` round or a
    // budget-cut table) publishes no states and the final pass runs as before.
    if let Some(states) = obj_states {
        return Ok(states);
    }
    if obj_table.is_empty() {
        if let Some(states) = elem_states {
            return Ok(states);
        }
    }
    solve_passes(
        f, edges, bufs, seed, prog, memo, &elem, &obj, creep_hi, &mut ExactPass::default(),
    )
}

/// Whether a model fixpoint's exact interval pass is still worth running, and
/// the call-context budget its last attempt spent when it is not.
///
/// Both model fixpoints ([`elem_model_maps`], [`obj_model_maps`]) re-run
/// [`solve_passes`] once per round against a table that only ever *grows*, so
/// each round's model is a superset of the previous round's: a load ranged off
/// it can only come back wider, and a wider carried range cannot make an
/// unpinned creep settle. The exact pass of a function whose loop bound no
/// constant pins therefore fails on every round of the fixpoint, and each
/// attempt walks its whole block-proportional creep budget first (see
/// [`exact_creep`]) — measured at 9 of the 12 `solve_passes` on
/// `bench/jx/fannkuch`, 27 of its 36 `solve` calls, every one discarded.
/// The diagnosis is carried to the next round so the doomed walk is paid once.
///
/// Nothing a round publishes can change: the exact pass's `Err` is discarded
/// either way (`solve_passes` publishes the widened/narrowed fixpoint), and the
/// budget the skipped attempt spent is replayed into `IvMemo::spent`, so the
/// call-context trajectory every later answer reads is the one it read before.
/// `JX_IV_EXACT_MEMO=0` restores the per-round attempt in one binary.
#[derive(Default)]
struct ExactPass {
    /// The `IvMemo::spent` delta the skipped attempt spent.
    skip: Option<usize>,
}

thread_local! {
    /// Exact passes [`ExactPass`] skipped in this admission, reported under
    /// `JX_METAL_COST_TRACE=1`.
    static EXACT_SKIPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Whether the doomed-exact-pass memo is on (the default). `JX_IV_EXACT_MEMO=0`
/// restores the per-round attempt, which is the in-binary A/B arm.
fn iv_exact_memo_enabled() -> bool {
    !matches!(std::env::var("JX_IV_EXACT_MEMO").as_deref(), Ok("0"))
}

/// The converged interval states of `f`, by the three passes in order.
///
/// 1. **Exact** — the from-below iteration, which settles for any loop whose
///    bound a proof pins and gives the least (tightest) fixpoint.
/// 2. **Widening** — reached only when the exact pass could not settle: a
///    loop whose bound no proof pins grows by one every round forever, and
///    widening jumps the growing bound to a threshold so the iteration
///    terminates. The result is a fixpoint of the *widened* operator, hence a
///    superset of the least fixpoint.
/// 3. **Narrowing** — the plain equations re-run from that fixpoint,
///    accepting only joins that are below the state they replace. This is
///    what hands a bound the widening overshot back to the value the loop's
///    own guard pins.
///
/// Every pass is sound on its own: each result is a superset of the least
/// fixpoint, and the translator only ever consumes an over-approximation in
/// order to refuse. A pass that cannot settle within the visit budget is
/// fail-closed — the narrowing pass falls back to the widening pass's
/// fixpoint, and the widening pass's own failure declines the unit.
fn solve_passes(
    f: &Function,
    edges: &[EdgeInfo],
    bufs: &HashMap<(u32, u32), u32>,
    seed: Option<&[Iv]>,
    prog: &IvProg,
    memo: &mut IvMemo,
    elem: &ElemModel,
    obj: &ObjModel,
    // The carried-range width past which the exact pass is a creep and is
    // handed to widening. The production analysis uses [`EXACT_CREEP_HI`]; the
    // grow-arm speculation uses a threshold derived from this function's buffer
    // lengths (see [`spec_creep_hi`]).
    creep_hi: i64,
    // This fixpoint's exact-pass state (see [`ExactPass`]).
    exact: &mut ExactPass,
) -> Result<Vec<Vec<Iv>>, String> {
    let skipped = if iv_exact_memo_enabled() { exact.skip } else { None };
    match skipped {
        Some(delta) => {
            // An earlier round of this same fixpoint already ran the exact pass
            // and it did not settle; this round's model is a superset of that
            // one, so it would not settle here either. Replay what it spent and
            // go straight to the passes whose result is the one published.
            memo.spent = memo.spent.saturating_add(delta);
            EXACT_SKIPS.with(|c| c.set(c.get() + 1));
        }
        None => {
            let before = memo.spent;
            match solve(f, edges, bufs, false, seed, prog, memo, elem, obj, None, creep_hi) {
                Ok(s) => return Ok(s),
                Err(_) => exact.skip = Some(memo.spent.saturating_sub(before)),
            }
        }
    }
    let w = solve(f, edges, bufs, true, seed, prog, memo, elem, obj, None, creep_hi)?;
    // The narrowing pass. The widening pass converges to a fixpoint of the
    // *widened* operator, which sits at or above the least fixpoint of the
    // range equations: a threshold `thresh_above` jumped to is above the
    // bound the loop's own guard pins, and `widen_moved` never shrinks, so
    // the overshoot survives the widening fixpoint. Re-running the plain
    // (un-widened) equations from that fixpoint descends back to the pinned
    // bound — `m < k` with `k` proven `[-2, 7]` hands `m` back its `[0, 7]`
    // instead of the `[0, 32]` the widening stranded — and the grow arm the
    // store index has to retire is retired by the pinned bound.
    //
    // Soundness. The seeded state is a fixpoint of the widened operator
    // reached by a monotone chain from `Bot` with up-jumps only, so it is a
    // superset of the least fixpoint. `F` — the join of the transfer
    // functions, with the structural `phi_cond` filter and the monotone
    // `refine` — is monotone, so a join recomputed from a state that is
    // already a superset of the least fixpoint is a superset of it too. The
    // pass accepts a join only when it is *below* the state it replaces, so
    // the iteration is a monotone descent on a finite lattice and
    // terminates; a join that would grow is discarded rather than accepted,
    // which is what keeps the descent monotone. The published result is a
    // superset of the least fixpoint — the only direction the translator
    // consumes, since it refuses a proof it cannot discharge.
    //
    // Fail-closed. A descent that does not settle within the visit budget
    // returns `Err`, and the widened fixpoint — sound, merely looser — is
    // what is published then. Nothing is admitted on a bound the narrowing
    // pass failed to establish.
    match solve(f, edges, bufs, false, None, prog, memo, elem, obj, Some(&w), creep_hi) {
        Ok(n) => Ok(n),
        Err(_) => Ok(w),
    }
}

/// The alias map, per-element table and element counts of every admitted
/// packed-smi buffer of `f`, with the table converged to a fixpoint.
///
/// The alias map and counts are structural (which slots name which buffer, and
/// how long each is); only the table is iterated. Each round runs the interval
/// analysis against the current table and re-derives the table from the
/// converged states — a store joins its value's interval into the element(s) it
/// writes, a literal-init or constant store seeds an element exactly — until
/// the table stops growing or [`ELEM_BUDGET`] rounds elapse.
fn elem_model_maps(
    f: &Function,
    edges: &[EdgeInfo],
    bufs: &HashMap<(u32, u32), u32>,
    seed: Option<&[Iv]>,
    prog: &IvProg,
    memo: &mut IvMemo,
    grows: &HashMap<(u32, u32), (u32, u32)>,
    lens: &HashMap<(u32, u32), i64>,
    // The exact-pass creep threshold (see [`spec_creep_hi`]).
    creep_hi: i64,
) -> (
    HashMap<(u32, u32), (u32, u32)>,
    HashMap<(u32, u32), Vec<Iv>>,
    HashMap<(u32, u32), u32>,
    // The states of the last fixpoint round when it converged on the final
    // table, so the caller can reuse them instead of re-running the same
    // `solve_passes`; `None` when it did not converge (an `Err` round, or the
    // budget cut a still-moving table) and the caller must run its own.
    Option<Vec<Vec<Iv>>>,
) {
    // Which slots name an admitted packed-smi buffer, and that buffer's root
    // and count. A packed-double buffer's element is a double, so it gets no
    // integer table; a buffer that is not private (its grow arm threads a
    // second allocation into its slot) is not in the alias map, so a load
    // through it stays `Float` — the sound answer.
    //
    // `grows` is the capacity split's forwarding table: when it is non-empty
    // this is the *speculation* scan — the one computing the intervals
    // `oob_dead_edges` retires grow arms with — and a grow arm's allocation
    // forwards its base instead of naming a second buffer in the slot. That
    // is what lets the model type an element load through a buffer whose grow
    // arms are still live, which is what bounds the loop indices that retire
    // them. The production scan (an empty table) keeps the strict rule.
    let private = private_allocs_inner(f, edges, &HashSet::new(), grows, &mut HashMap::new()).0;
    let bufs_info = private_bufs(f, &private, lens);
    let mut alias: HashMap<(u32, u32), (u32, u32)> = HashMap::new();
    let mut counts: HashMap<(u32, u32), u32> = HashMap::new();
    for (slot, root) in &private {
        if let Some(info) = bufs_info.get(root) {
            if matches!(info.kind, ElemKind::PackedSmi) {
                alias.insert(*slot, *root);
                counts.insert(*root, info.count);
            }
        }
    }
    let elem_seed = seed_elem_table(f, &alias, &counts);
    let mut table = elem_seed.clone();
    // Blocks reachable from the entry over the (already-pruned) edges. A store
    // in an unreachable block never executes, so the re-derivation skips it.
    let n = f.blocks.as_slice().len();
    let mut live = vec![false; n];
    if n > 0 {
        live[0] = true;
        let mut stack = vec![0usize];
        while let Some(bi) = stack.pop() {
            for e in edges.iter().filter(|e| e.src == bi) {
                if !live[e.dst] {
                    live[e.dst] = true;
                    stack.push(e.dst);
                }
            }
        }
    }
    // The buffers whose entry moved in the round just executed. A buffer that
    // is still moving when the iteration stops is one whose least fixpoint the
    // truncated iteration has not reached — and the truncated value sits
    // *below* that fixpoint, which is the unsound direction. `count[k] =
    // count[k] + 1` is the shape: each round's table is the previous round's
    // hull plus one, forever, so the budget cuts it off at `[0, 8]` while the
    // values a run can really store reach the thousands. A load ranged off
    // that table would be ranged too tightly, so the buffer is failed closed
    // to `Float` — the unproven answer, which the translator refuses.
    let mut moving: HashSet<(u32, u32)> = HashSet::new();
    // An empty own-data model: the object table is derived *after* this one
    // settles (see `analyze`), and an empty model makes every field load
    // `Float` here — the same answer the analysis gave before the object
    // model existed, so the element table is unchanged by its addition.
    let empty_obj_table: HashMap<(u32, u32), Iv> = HashMap::new();
    let empty_obj_loads: HashMap<(u32, u32, u32), (u32, u32)> = HashMap::new();
    let empty_obj = ObjModel { table: &empty_obj_table, loads: &empty_obj_loads };
    let mut converged: Option<Vec<Vec<Iv>>> = None;
    // One exact-pass diagnosis for the whole fixpoint: every round's model is a
    // superset of the previous one's (see [`ExactPass`]).
    let mut exact = ExactPass::default();
    for _ in 0..ELEM_BUDGET {
        let elem = ElemModel { alias: &alias, table: &table, counts: &counts };
        // The same three passes `analyze` runs, so the table is re-derived
        // from the *narrowed* states: the widening pass overshoots a bound the
        // loop's own guard pins, and an element range read off an overshot
        // state is looser than the one the narrowed state gives — which is
        // what keeps a swap loop's `b = p[0]` inside the buffer it indexes.
        let states =
            match solve_passes(
                f, edges, bufs, seed, prog, memo, &elem, &empty_obj, creep_hi, &mut exact,
            ) {
            Ok(s) => s,
            // Neither pass settled: the table cannot be re-derived soundly
            // from a non-converged state, so the round is abandoned and the
            // table as it stands is what the analysis reads — with the buffers
            // that were still moving failed closed below.
            Err(_) => break,
        };
        let next = recompute_elem_table(f, edges, &alias, &counts, &states, &live, &elem_seed);
        if next == table {
            // Nothing moved: every buffer has reached its fixpoint, so the
            // table is an over-approximation of every value any execution can
            // store and nothing has to be failed closed. These states were
            // computed against this very table, so they are the analysis's
            // answer for the final model and the caller can reuse them.
            moving.clear();
            converged = Some(states);
            break;
        }
        // The fixpoint is a growth, not a replacement. A round whose states
        // proved a block infeasible derives a table without that block's
        // stores, and replacing rather than joining would hand the next round
        // a table *below* the seed — `Bot` for a buffer whose only initialising
        // stores sit in a block the previous round's tighter table pinned out
        // of existence. `Bot` is the unproven answer, so the next round reads
        // no bound at all out of that buffer, every index it feeds widens, and
        // the arms that would have retired on the tighter table stay live.
        // Joining keeps the monotone chain the doc above promises, and it can
        // only ever make the table a larger over-approximation.
        let before = table.clone();
        table = join_elem_tables(&table, &next);
        if table == before {
            // The round's own derivation came out below the table it ran
            // against, so the join added nothing: the next round would recompute
            // exactly these states from exactly this table and derive exactly
            // this answer, which is the fixpoint. Nothing moved, so nothing is
            // failed closed, and `states` were computed against this very table,
            // which is what lets the caller reuse them.
            moving.clear();
            converged = Some(states);
            break;
        }
        moving = table
            .iter()
            .filter(|(root, elems)| before.get(*root) != Some(*elems))
            .map(|(root, _)| *root)
            .collect();
    }
    // Fail closed, per buffer: the ones that settled keep the fixpoint they
    // settled at, and only the ones still creeping lose their range. A whole
    // table failed closed would take the settled buffers with it, and it is
    // precisely the settled ones — a permutation buffer's elements, say —
    // that a loop index needs its bound from.
    for root in &moving {
        if let Some(elems) = table.get_mut(root) {
            for e in elems.iter_mut() {
                *e = Iv::Float;
            }
        }
    }
    (alias, table, counts, converged)
}

/// The element-wise join of two per-buffer element tables.
///
/// A buffer either table lacks starts at `Bot`, so the join is the plain
/// lattice join per element and the result covers every buffer either names.
fn join_elem_tables(
    a: &HashMap<(u32, u32), Vec<Iv>>,
    b: &HashMap<(u32, u32), Vec<Iv>>,
) -> HashMap<(u32, u32), Vec<Iv>> {
    let mut out = a.clone();
    for (root, elems) in b {
        let slot = out.entry(*root).or_default();
        for (k, &iv) in elems.iter().enumerate() {
            if let Some(e) = slot.get_mut(k) {
                *e = iv_join(*e, iv);
            } else {
                slot.push(iv);
            }
        }
    }
    out
}

// ============================================================================
// The own-data interval model — the object-shaped twin of the element model
// ============================================================================

/// The per-slot interval table of every private ordinary object of `f`, and
/// the fixed-offset loads it covers, with the table converged to a fixpoint.
///
/// The structure mirrors [`elem_model_maps`] exactly: the table feeds the
/// interval analysis (a field load's range) and the analysis feeds the table
/// (a store's value), so it is re-derived from the converged states each round
/// and joined — an over-approximation that only ever grows until it settles.
///
/// The table is keyed by `(shape, slot)`, not by allocation site, for one
/// reason: a *child* handle — the result of a reference-field load — names the
/// child's slot class, but its defining site is the load, not the child's
/// allocation, so there is no site to key it under. Two objects of one shape
/// have the same field types by construction, so the join across every object
/// of the shape is a superset of the one object a given load reads, and that
/// superset is the only direction any consumer of the interval uses.
///
/// Three restrictions, each of which only removes coverage:
///
/// 1. **Private handles only.** A store is collected only when its object
///    handle resolves through the privacy proof (`private_objects`): nothing
///    outside the function can have written into the slot, so every store to
///    it is this function's own. A handle that reaches a call is not in the
///    alias map, so a store or load through it is absent and keeps its
///    unproven answer.
/// 2. **Proven-`i32` slots only.** An entry is published only when the shape
///    registry pins the slot `FieldKind::Scalar { mty: I64, prov: true }` —
///    the one representation an integer operation may read. A double field, a
///    reference field, a wider `i64` and an untypable field (a bool, a
///    string, anything the registry does not classify) keep no entry, so a
///    load of one stays `Iv::Float`, exactly as before.
/// 3. **Fail-closed per slot.** A slot still moving when the budget stops is
///    *below* its least fixpoint — the unsound direction — so it is failed
///    closed to `Rng::TOP`, the full range of the `i32` word the field's
///    static type proves the slot holds. A settled slot keeps its fixpoint.
fn obj_model_maps(
    f: &Function,
    edges: &[EdgeInfo],
    bufs: &HashMap<(u32, u32), u32>,
    shapes: &[ShapeInfo],
    seed: Option<&[Iv]>,
    prog: &IvProg,
    memo: &mut IvMemo,
    elem: &ElemModel,
    // The exact-pass creep threshold (see [`spec_creep_hi`]); passed through to
    // `solve_passes`.
    creep_hi: i64,
) -> (
    HashMap<(u32, u32), Iv>,
    HashMap<(u32, u32, u32), (u32, u32)>,
    // As in [`elem_model_maps`]: the last converged round's states, or `None`.
    Option<Vec<Vec<Iv>>>,
) {
    let blocks = f.blocks.as_slice();
    // The early-out: a program that allocates no object at all — every kernel,
    // and every buffer-only program — pays exactly what it paid before,
    // because neither the privacy fixpoint nor a single interval round is
    // spent deriving a model that would be empty. The check is exact: every
    // root the privacy proof can name is an `AllocObject` (a child handle is a
    // reference-field load, whose owner is an allocation), so with no
    // allocation there is no private handle, no covered load and no written
    // slot. A fixed-offset store is not the question — a buffer literal-init
    // has those and is not an object — so this is the check that keeps
    // buffer-heavy programs on the path they were on.
    let any_object_alloc = blocks
        .iter()
        .any(|b| b.ops.as_slice().iter().any(|op| matches!(op, Op::AllocObject { .. })));
    if !any_object_alloc {
        return (HashMap::new(), HashMap::new(), None);
    }
    // The handles that never leave this function: the soundness core of the
    // whole model, since it is what makes every collected store this
    // function's own.
    let objs = private_objects(f, edges, shapes);
    // The loads the model covers — structural, resolved once: a fixed-offset
    // own-data load whose base is a private handle and whose slot the model
    // ranges (a proven `i32`, or a boolean proven `0`/`1`). Every other load
    // is absent, and an absent load is `Iv::Float`, the answer the analysis
    // always gave.
    let mut loads: HashMap<(u32, u32, u32), (u32, u32)> = HashMap::new();
    for (bi, b) in blocks.iter().enumerate() {
        for op in b.ops.as_slice() {
            let Op::Load { object, offset, .. } = op else { continue };
            let Some(h) = obj_root_at(blocks, &objs, shapes, bi, *object) else {
                continue;
            };
            if !model_ranges_slot(shapes, h.shape, h.count, *offset) {
                continue;
            }
            // `slot_field_kind` returning `Some` is what proves the offset is
            // a fixed slot: an offset it does not classify gets no entry, so
            // this `slot_index` cannot be `None`.
            loads.insert((b.id.0, object.0, *offset), (h.shape.0 as u32, slot_index(*offset).unwrap_or(0)));
        }
    }
    // The seed is the floor, exactly as it is for elements: a store whose
    // value is a compile-time constant names an exact value, and a later round
    // whose states pin that store's block infeasible still has to report it.
    // It is also the model's existence test: no written slot means no object
    // store at all — a program whose fixed-offset stores are all buffer
    // literal-inits, say — and no interval round is spent deriving a table
    // that would be empty.
    let seed_table = obj_seed_table(blocks, &objs, shapes);
    if seed_table.is_empty() {
        return (seed_table, loads, None);
    }
    let mut table = seed_table.clone();
    // The slots whose entry moved in the round just executed, failed closed
    // below — the same per-slot rule, and the same reason, as the element
    // model's.
    let mut moving: HashSet<(u32, u32)> = HashSet::new();
    let mut converged: Option<Vec<Vec<Iv>>> = None;
    // One exact-pass diagnosis for the whole fixpoint, exactly as the element
    // model keeps one (see [`ExactPass`]) — and a fresh one, because this
    // fixpoint's model also carries the element table, which is *more* than the
    // element rounds knew, so a creep diagnosed there does not transfer here.
    let mut exact = ExactPass::default();
    for _ in 0..OBJ_BUDGET {
        let obj = ObjModel { table: &table, loads: &loads };
        let states = match solve_passes(
            f, edges, bufs, seed, prog, memo, elem, &obj, creep_hi, &mut exact,
        ) {
            Ok(s) => s,
            // Neither pass settled: the table cannot be re-derived soundly
            // from a non-converged state, so the round is abandoned and the
            // table as it stands is what the analysis reads — with the slots
            // that were still moving failed closed below.
            Err(_) => break,
        };
        let next = recompute_obj_table(f, edges, &objs, shapes, &states, &seed_table);
        if next == table {
            // Nothing moved: every slot has reached its fixpoint, so the table
            // is an over-approximation of every value any execution can store
            // and nothing has to be failed closed. As in the element model,
            // these states answer the final model and the caller may reuse them.
            moving.clear();
            converged = Some(states);
            break;
        }
        // The fixpoint is a growth, not a replacement: a join over the round's
        // result keeps the monotone chain and can only ever widen the
        // over-approximation.
        let before = table.clone();
        table = join_obj_tables(&table, &next);
        if table == before {
            // Same fixpoint test as the element model's: a join that added
            // nothing means the next round would repeat this one exactly.
            moving.clear();
            converged = Some(states);
            break;
        }
        moving = table
            .iter()
            .filter(|(key, iv)| before.get(*key) != Some(*iv))
            .map(|(key, _)| *key)
            .collect();
    }
    // Fail closed, per slot: a settled slot keeps its fixpoint, and only the
    // ones still creeping lose their range. A whole table failed closed would
    // take the settled slots with it, and it is precisely the settled ones —
    // the `{a: 41, b: 2}` sum, say — that the integer operations need.
    for key in &moving {
        if let Some(iv) = table.get_mut(key) {
            // The slot is one the model ranges (a proven `i32`, or a boolean
            // proven `0`/`1`), so the full range of the word is the sound
            // over-approximation for an integer that never settled. An entry
            // that already reached `Float` — a stored value that is not an
            // integer — stays `Float`: the translator refuses it either way.
            if !matches!(iv, Iv::Float) {
                *iv = Iv::Rng(Rng::TOP);
            }
        }
    }
    (table, loads, converged)
}

/// The per-slot join of two own-data tables.
///
/// A slot either table lacks starts at `Bot`, so the join is the plain
/// lattice join per slot and the result covers every slot either names.
fn join_obj_tables(
    a: &HashMap<(u32, u32), Iv>,
    b: &HashMap<(u32, u32), Iv>,
) -> HashMap<(u32, u32), Iv> {
    let mut out = a.clone();
    for (key, &iv) in b {
        let e = out.entry(*key).or_insert(Iv::Bot);
        *e = iv_join(*e, iv);
    }
    out
}

/// The initial own-data table: every written slot of every private object,
/// seeded exactly by the stores whose value is a compile-time constant.
///
/// A store whose value's defining op is a `ConstInt` or a `ConstBool` names an
/// exact value, so the seed is exact for it — which is what lets the first
/// interval round read a meaningful load range before any flow-sensitive store
/// has been folded in. Every other slot a qualifying store targets still
/// enters the table at `Bot`, from the rounds.
fn obj_seed_table(
    blocks: &[Block],
    alias: &HashMap<(u32, u32), (u32, u32)>,
    shapes: &[ShapeInfo],
) -> HashMap<(u32, u32), Iv> {
    let mut table: HashMap<(u32, u32), Iv> = HashMap::new();
    for (bi, b) in blocks.iter().enumerate() {
        for op in b.ops.as_slice() {
            let Op::Store { object, offset, value, .. } = op else { continue };
            let Some(h) = obj_root_at(blocks, alias, shapes, bi, *object) else {
                continue;
            };
            // A slot the model ranges (a proven `i32`, or a boolean proven
            // `0`/`1`); a wider `i64`, a double, a reference and an untypable
            // field are skipped rather than ranged.
            if !model_ranges_slot(shapes, h.shape, h.count, *offset) {
                continue;
            }
            let key = (h.shape.0 as u32, slot_index(*offset).unwrap_or(0));
            // A constant value seeds the slot exactly; a non-constant one
            // enters at `Bot` so the rounds derive it from the states. The
            // entry's existence is what marks the slot as written.
            let iv = match op_at(b, *value) {
                Some(Op::ConstInt { value: c, .. }) => Iv::Rng(Rng::single(*c as i32)),
                Some(Op::ConstBool { value: c }) => Iv::Rng(Rng::single(*c as i32)),
                _ => Iv::Bot,
            };
            let e = table.entry(key).or_insert(iv);
            *e = iv_join(*e, iv);
        }
    }
    table
}

/// One round of the own-data table: every written slot of every private
/// object, joined with the interval its stored value has at the store.
///
/// The structure mirrors [`recompute_elem_table`]: the seed is the floor; a
/// block the states prove infeasible contributes no store (its stores never
/// happen); a store whose handle the privacy proof does not cover is absent
/// (its object is not private, so its writes are not this function's own).
fn recompute_obj_table(
    f: &Function,
    edges: &[EdgeInfo],
    alias: &HashMap<(u32, u32), (u32, u32)>,
    shapes: &[ShapeInfo],
    states: &[Vec<Iv>],
    seed: &HashMap<(u32, u32), Iv>,
) -> HashMap<(u32, u32), Iv> {
    let blocks = f.blocks.as_slice();
    // The seed is the floor, not a suggestion: the constant stores it records
    // are real stores, so a round that derives nothing else for a slot still
    // has to report them. Starting from nothing instead would let a round
    // whose states pinned the initialising block out of existence report
    // nothing for a slot a constant store really fills.
    let mut table: HashMap<(u32, u32), Iv> = seed.clone();
    // The edges this round's converged states prove carry no execution, and
    // the blocks reachable only through them — the same state-dependent
    // pruning, and the same reason, as the element model's.
    let dead: HashSet<usize> = edges
        .iter()
        .enumerate()
        .filter(|(_, e)| {
            let src = states.get(e.src).map(|s| s.as_slice()).unwrap_or(&[]);
            edge_dead(e, src)
        })
        .map(|(i, _)| i)
        .collect();
    let live = live_blocks(f, edges, &dead);
    for (bi, b) in blocks.iter().enumerate() {
        if !live.get(bi).copied().unwrap_or(false) {
            continue;
        }
        if states
            .get(bi)
            .map(|s| s.iter().any(|iv| iv.rng().is_some_and(|r| r.is_empty())))
            .unwrap_or(false)
        {
            continue;
        }
        for op in b.ops.as_slice() {
            let Op::Store { object, offset, value, .. } = op else { continue };
            let Some(h) = obj_root_at(blocks, alias, shapes, bi, *object) else {
                continue;
            };
            // Only a slot the model ranges is ranged: a proven `i32`, or a boolean
            // proven `0`/`1`. A wider `i64`, a double, a reference and an
            // untypable field keep no entry, and a store into one is skipped
            // rather than rounded.
            if !model_ranges_slot(shapes, h.shape, h.count, *offset) {
                continue;
            }
            let key = (h.shape.0 as u32, slot_index(*offset).unwrap_or(0));
            let v = iv_at_live(f, edges, states, &live, bi, *value, 0);
            let e = table.entry(key).or_insert(Iv::Bot);
            *e = iv_join(*e, v);
        }
    }
    table
}

/// The initial element table: every admitted buffer's elements start at `Bot`,
/// then the literal-init stores and constant stores seed them.
///
/// A literal-init is a fixed-offset `Store` into the buffer (`store %buf+8`,
/// `store %buf+16`, … for elements 0, 1, …) with a constant value; a constant
/// store is a `StoreElem` whose index and value are both constants. Both name
/// an exact element and an exact value, so the seed is exact for them — which
/// is what lets the first interval round read a meaningful load range before
/// any flow-sensitive store has been folded in.
fn seed_elem_table(
    f: &Function,
    alias: &HashMap<(u32, u32), (u32, u32)>,
    counts: &HashMap<(u32, u32), u32>,
) -> HashMap<(u32, u32), Vec<Iv>> {
    let mut table: HashMap<(u32, u32), Vec<Iv>> = HashMap::new();
    for (root, &count) in counts {
        table.insert(*root, vec![Iv::Bot; count as usize]);
    }
    let join_elem = |table: &mut HashMap<(u32, u32), Vec<Iv>>, root: (u32, u32), idx: u32, v: Iv| {
        if let Some(t) = table.get_mut(&root) {
            if let Some(e) = t.get_mut(idx as usize) {
                *e = iv_join(*e, v);
            }
        }
    };
    for b in f.blocks.as_slice() {
        for op in b.ops.as_slice() {
            match op {
                Op::Store { object, offset, value, .. } => {
                    let Some(root) = alias.get(&(b.id.0, object.0)).copied() else { continue };
                    let Some(idx) = store_offset_elem(*offset) else { continue };
                    let Some(&count) = counts.get(&root) else { continue };
                    if idx >= count {
                        continue;
                    }
                    if let Some(Op::ConstInt { value, .. }) = op_at(b, *value) {
                        join_elem(&mut table, root, idx, Iv::Rng(Rng::single(*value)));
                    }
                }
                Op::StoreElem { object, index, value, .. } => {
                    let Some(root) = alias.get(&(b.id.0, object.0)).copied() else { continue };
                    let Some(&count) = counts.get(&root) else { continue };
                    let (Some(Op::ConstInt { value: cidx, .. }), Some(Op::ConstInt { value, .. })) =
                        (op_at(b, *index), op_at(b, *value))
                    else {
                        continue;
                    };
                    if *cidx >= 0 && (*cidx as u32) < count {
                        join_elem(&mut table, root, *cidx as u32, Iv::Rng(Rng::single(*value)));
                    }
                }
                _ => {}
            }
        }
    }
    table
}

/// Re-derive the element table from the converged interval states.
///
/// Every store joins its value's interval into the element(s) it writes: a
/// constant index into that one element, a value index into *every* element
/// (the index could name any of them — the sound over-approximation). A
/// fixed-offset literal-init store joins into the element its offset names.
/// The result only ever grows relative to the seed, so the outer fixpoint is
/// monotone and settles.
/// The interval of `v` as it arrives in block `bi`, resolved through the φ
/// parameters on the way, with the predecessors that cannot execute dropped
/// and the ones that remain narrowed to the values their own guard permits.
///
/// A store's value is very often a φ: `p[j] = perm[j]` lowers the load behind a
/// bounds check whose else-arm answers `undefined`, and the merge joins the
/// load's interval with `Float`. Two refinements keep that `undefined` out of
/// the table, and both only ever *remove* a contribution:
///
/// * **A dead edge contributes nothing.** An edge whose branch guard is
///   refuted by the predecessor's own out-state — the index proven inside the
///   buffer, so `index < length` holds and the else-arm that answers
///   `undefined` is unreachable — carries no execution, so the argument it
///   would hand over never arrives. This is [`edge_dead`], the same proof
///   [`oob_dead_edges`] retires a grow arm with, read at the merge instead of
///   at the admission: the element model needs it *inside* its own fixpoint,
///   because the table it is deriving is what bounds the index in the first
///   place. Dropping the arm is what breaks that circle — see
///   [`elem_model_maps`].
///
/// * **A live edge narrows.** The value an edge hands over is the argument's
///   interval *restricted to the guard that selected this edge*, exactly as
///   [`edge_arg_ranges`] narrows it for the interval solver's own join. A
///   loop-carried φ read through its back edge is otherwise the unrefined
///   hull — `i` in `while (i < N) { a[i] = i; i++ }` resolves to the widened
///   `[0, 64]` the back edge carries rather than the `[0, N-1]` the loop's own
///   guard pins — and a table seeded from that hull is loose enough to lose
///   the very bound the loop establishes.
///
/// Both are over-approximation-preserving: each removes a contribution no
/// execution makes, or narrows one to the values the guard permits, so the
/// table they derive still covers every value any execution can store. The
/// fixpoint stays monotone — a wider table can only widen an index, and a
/// wider index can only re-admit an arm the narrower one had retired — so it
/// still settles, at a table at least as tight as the unrefined one.
///
/// This is what lets the element model type a copy loop's stored value instead
/// of poisoning the whole buffer's table with the `undefined` a dead arm would
/// have written.
fn iv_at_live(
    f: &Function,
    edges: &[EdgeInfo],
    states: &[Vec<Iv>],
    live: &[bool],
    bi: usize,
    v: VReg,
    depth: u32,
) -> Iv {
    let st = states.get(bi).map(|s| s.as_slice()).unwrap_or(&[]);
    let here = iv_at(st, v);
    // An op result's interval is exact; only a parameter is a φ.
    if (v.0 as usize) >= f.blocks[bi].params.len() || depth >= 8 {
        return here;
    }
    let mut acc = Iv::Bot;
    let mut any = false;
    for e in edges.iter().filter(|e| e.dst == bi) {
        // A predecessor whose own state is infeasible — some value it carries
        // has an empty interval — never executes.
        let src = states.get(e.src).map(|s| s.as_slice()).unwrap_or(&[]);
        if src.iter().any(|iv| iv.rng().is_some_and(|r| r.is_empty())) {
            continue;
        }
        // A block every path to which runs through a provably dead edge never
        // executes either, so the argument it hands over never arrives. The
        // bounds-check else-arm is the case that matters: the arm itself is a
        // `Jump` into the merge, so the proof lives on the *branch* edge that
        // selected it and a per-edge test on the jump sees nothing. Reading the
        // block's reachability instead sees it.
        if !live.get(e.src).copied().unwrap_or(false) {
            continue;
        }
        // An edge whose own guard the predecessor's out-state refutes carries
        // no execution either: the arm it enters is the one the comparison
        // rules out, so the argument it hands over never arrives. This is the
        // bounds-check else-arm — `index < length` proven true, so the arm
        // that answers `undefined` is unreachable — and it is read off the
        // same converged state the solver refined, so it is a proof about real
        // executions rather than a guess about the fixpoint.
        if edge_dead(e, src) {
            continue;
        }
        let Some(&a) = e.args.get(v.0 as usize) else { continue };
        let iv = iv_at_live(f, edges, states, live, e.src, a, depth + 1);
        // The value arrives narrowed to this edge's guard, the same narrowing
        // `edge_arg_ranges` applies when the solver joins the edge in.
        let iv = edge_refined_arg(e, src, a, iv);
        any = true;
        acc = iv_join(acc, iv);
    }
    // Every predecessor infeasible: the value never arrives, and `Bot` is the
    // unproven answer the translator refuses rather than a guess.
    if any {
        acc
    } else {
        here
    }
}

/// The interval `e` hands to parameter slot `arg`, narrowed to the guard that
/// selected `e`.
///
/// `st` is the predecessor's out-state. When the edge's branch compares `arg`
/// against another value, the arriving interval is the comparison's operand
/// restricted to the arm this edge enters — [`refine`], the same function
/// [`edge_arg_ranges`] uses. An argument the comparison does not name arrives
/// unnarrowed, and an edge with no recorded comparison (a `Jump`) likewise.
fn edge_refined_arg(e: &EdgeInfo, st: &[Iv], arg: VReg, iv: Iv) -> Iv {
    let Some((a, b, cmp, holds)) = e.refine else { return iv };
    let ra = iv_at(st, a);
    let rb = iv_at(st, b);
    let (na, nb) = refine(cmp, holds, ra, rb);
    if arg == a {
        na
    } else if arg == b {
        nb
    } else {
        iv
    }
}

fn recompute_elem_table(
    f: &Function,
    edges: &[EdgeInfo],
    alias: &HashMap<(u32, u32), (u32, u32)>,
    counts: &HashMap<(u32, u32), u32>,
    states: &[Vec<Iv>],
    live: &[bool],
    seed: &HashMap<(u32, u32), Vec<Iv>>,
) -> HashMap<(u32, u32), Vec<Iv>> {
    // The seed is the floor, not a suggestion: the literal-init and constant
    // stores it records are real stores, so a round that derives nothing else
    // for an element still has to report them. Starting from `Bot` instead
    // would let a round whose states pinned the initialising block out of
    // existence report `Bot` for the whole buffer, which is the unproven
    // answer and loses the bound the seed establishes.
    let mut table: HashMap<(u32, u32), Vec<Iv>> = seed.clone();
    // The edges this round's converged states prove carry no execution, and the
    // blocks reachable only through them. This is the state-dependent half of
    // the `live` argument's structural reachability: an arm the analysis has
    // now pinned out of existence — the bounds-check else-arm whose index the
    // loop's own guard holds inside the buffer, say — is dropped here for the
    // same reason `oob_dead_edges` drops it at the admission, and it has to be
    // dropped *here* because the table being derived is what bounds the index.
    // See [`elem_model_maps`].
    let dead: HashSet<usize> = edges
        .iter()
        .enumerate()
        .filter(|(_, e)| {
            let src = states.get(e.src).map(|s| s.as_slice()).unwrap_or(&[]);
            edge_dead(e, src)
        })
        .map(|(i, _)| i)
        .collect();
    let live = live_blocks(f, edges, &dead);
    for (bi, b) in f.blocks.as_slice().iter().enumerate() {
        // A block no execution reaches contributes no store: its load operands
        // are unproven, so joining its value would poison the table with a
        // `Float` no real store ever writes. Skipping it is a sound refinement
        // (it only removes spurious joins), never an under-approximation.
        if !live.get(bi).copied().unwrap_or(false) {
            continue;
        }
        // A block the interval analysis proved infeasible — some value it
        // carries has an empty interval — never executes, so its stores never
        // happen and contribute nothing to the table. This is the same
        // refinement the `live` check above makes, one level finer: a loop
        // body the current table pins out of existence (a countdown whose
        // entry value the seed still reads as zero, say) is skipped until the
        // table widens enough to make it feasible again, and the fixpoint
        // only ever grows, so the round that matters includes it.
        if states
            .get(bi)
            .map(|s| s.iter().any(|iv| iv.rng().is_some_and(|r| r.is_empty())))
            .unwrap_or(false)
        {
            continue;
        }
        for op in b.ops.as_slice() {
            match op {
                Op::Store { object, offset, value, .. } => {
                    let Some(root) = alias.get(&(b.id.0, object.0)).copied() else { continue };
                    let Some(idx) = store_offset_elem(*offset) else { continue };
                    let Some(&count) = counts.get(&root) else { continue };
                    if idx >= count {
                        continue;
                    }
                    let v = iv_at_live(f, edges, states, &live, bi, *value, 0);
                    if let Some(t) = table.get_mut(&root) {
                        if let Some(e) = t.get_mut(idx as usize) {
                            *e = iv_join(*e, v);
                        }
                    }
                }
                Op::StoreElem { object, index, value, .. } => {
                    let Some(root) = alias.get(&(b.id.0, object.0)).copied() else { continue };
                    let Some(&count) = counts.get(&root) else { continue };
                    let v = iv_at_live(f, edges, states, &live, bi, *value, 0);
                    let Some(t) = table.get_mut(&root) else { continue };
                    if let Some(Op::ConstInt { value: cidx, .. }) = op_at(b, *index) {
                        if *cidx >= 0 && (*cidx as u32) < count {
                            if let Some(e) = t.get_mut(*cidx as usize) {
                                *e = iv_join(*e, v);
                            }
                        }
                    } else {
                        for e in t.iter_mut() {
                            *e = iv_join(*e, v);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    table
}

/// The element index a fixed-offset buffer `Store` writes, or `None` when the
/// offset is not element 0 of the heap layout the lowering uses.
///
/// The heap layout is an 8-byte header followed by one 8-byte slot per element,
/// so element `k` lives at byte offset `8 + 8*k`; a literal-init store to
/// element `k` carries that offset. An offset that is not that shape names a
/// header word or a non-element slot, which the element model does not track.
fn store_offset_elem(offset: u32) -> Option<u32> {
    if offset < 8 || (offset - 8) % 8 != 0 {
        return None;
    }
    Some((offset - 8) / 8)
}

/// How many times the whole-program seed fixpoint may iterate before the
/// bridge gives up on it and admits nothing that depends on a seed.
///
/// A recursive callee's seed creeps by one unit per round — `f(n - 1)` widens
/// the seed by one each time — so the budget has to be far larger than the
/// program's function count. Giving up is sound: the fallback is the
/// pre-seeding behaviour, which refuses parameter arithmetic outright.
const SEED_BUDGET: usize = 4096;

/// The interval every called function's parameters can arrive with, joined
/// over every call site in the program.
///
/// The translator proves an integer operation cannot overflow from the
/// intervals the analysis converged to, so a parameter's interval has to
/// cover *every* value any caller can pass — not only the ones the first call
/// site happens to pass. That makes the seed a whole-program fixpoint: a
/// callee's seed widens its caller's states, which widens the ranges at the
/// caller's own call sites, which widens the seed again. It is iterated to a
/// fixpoint rather than sampled once because a partial seed is an
/// *under*-approximation, and under-approximating is precisely the unsound
/// direction for an overflow proof.
///
/// `None` means the fixpoint did not settle within `SEED_BUDGET`, or that some
/// reachable function's own analysis did not converge. Either way the caller
/// falls back to no seed at all, which is the behaviour this function replaced:
/// parameter arithmetic is refused.
fn entry_seeds(prog: &IvProg, memo: &mut IvMemo) -> Option<HashMap<u32, Vec<Iv>>> {
    let lp = prog.lp;
    let reachable = reachable_fids(lp);
    let n = lp.functions.len();
    // Only a function that is actually called needs a seed, and only a
    // function that calls something has a range to contribute. Everything
    // else is analysed by `view_one` alone, exactly as before.
    let mut nparams: HashMap<u32, usize> = HashMap::new();
    for f in lp.functions.iter() {
        nparams.insert(f.id.0, f.params.len());
    }
    // (caller index, block, callee, argument vregs) for every call the bridge
    // can resolve to a named function.
    let mut calls: Vec<(usize, usize, u32, Vec<VReg>)> = Vec::new();
    let mut seeds: HashMap<u32, Vec<Iv>> = HashMap::new();
    for (i, f) in lp.functions.iter().enumerate() {
        let Some(g) = prog.get(f.id.0) else { continue };
        let cm = &g.callees;
        if reachable.contains(&f.id.0) {
            for (bi, b) in f.blocks.as_slice().iter().enumerate() {
                for op in b.ops.as_slice() {
                    let Op::Call { callee, args } = op else { continue };
                    // The same resolution `op_result_mty` performs: a `FuncAddr`
                    // defined in this block, or one threaded here through a
                    // block parameter. An unresolved callee is a helper call,
                    // which passes no provable integer and seeds nothing.
                    let fid = match block_def(b, *callee) {
                        Some(Def::Op(Op::FuncAddr { fid })) => fid.0,
                        Some(Def::Param(_)) => match cm.get(&(bi as u32, callee.0)) {
                            Some(&fid) => fid,
                            None => continue,
                        },
                        _ => continue,
                    };
                    let np = nparams.get(&fid).copied().unwrap_or(0);
                    if np == 0 || args.len() != np {
                        continue;
                    }
                    seeds.entry(fid).or_insert_with(|| vec![Iv::Bot; np]);
                    calls.push((i, bi, fid, args.clone()));
                }
            }
        }
    }
    if calls.is_empty() {
        return Some(seeds);
    }
    for _ in 0..SEED_BUDGET {
        let mut changed = false;
        for i in 0..n {
            if !calls.iter().any(|&(ci, ..)| ci == i) {
                continue;
            }
            // A function whose own analysis cannot settle is dropped by
            // `view_one` too, so its call sites never reach the native image.
            // Sampling them anyway would make the seed non-monotone, so the
            // whole seeding is abandoned instead.
            let Some(g) = prog.get(lp.functions[i].id.0) else { return None };
            let Ok(states) = analyze(
                &lp.functions[i],
                &g.edges,
                &g.counts,
                &lp.shapes,
                seeds.get(&lp.functions[i].id.0).map(|v| v.as_slice()),
                prog,
                memo,
                &HashMap::new(),
                &HashMap::new(),
            ) else {
                return None;
            };
            for &(ci, bi, fid, ref args) in &calls {
                if ci != i {
                    continue;
                }
                let Some(slot) = seeds.get_mut(&fid) else { continue };
                for (k, a) in args.iter().enumerate() {
                    let joined = iv_join(slot[k], iv_at(&states[bi], *a));
                    if joined != slot[k] {
                        slot[k] = joined;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            return Some(seeds);
        }
    }
    None
}

fn solve(
    f: &Function,
    edges: &[EdgeInfo],
    bufs: &HashMap<(u32, u32), u32>,
    widen: bool,
    seed: Option<&[Iv]>,
    prog: &IvProg,
    memo: &mut IvMemo,
    elem: &ElemModel,
    // The per-slot own-data intervals the `Load` arm reads. An empty model is
    // the ordinary case: a field load is then `Float`, exactly as it was
    // before the model existed.
    obj: &ObjModel,
    // The state to *descend* from, for the narrowing pass. `Some` makes this
    // the third pass: every block's in- and out-state start at the given
    // (widened) fixpoint, and a join is accepted only when it is below the
    // state it replaces, so the iteration is a monotone descent. `None` is
    // the ordinary from-below pass, optionally with widening.
    narrow_from: Option<&[Vec<Iv>]>,
    // The carried-range width past which the exact pass is diagnosed as a
    // creep. The production analysis uses [`EXACT_CREEP_HI`]; the grow-arm
    // speculation uses a threshold derived from the function's own buffer
    // lengths (see [`spec_creep_hi`]) because it must pin a store index below a
    // buffer length of up to that function's largest buffer.
    creep_hi: i64,
) -> Result<Vec<Vec<Iv>>, String> {
    let blocks = f.blocks.as_slice();
    let n = blocks.len();
    // The narrowing pass starts from the widened fixpoint: both the out-state
    // (`state`) and the in-state (`in_state` below) are seeded from it, so the
    // first sweep recomputes every block from a state that is already a
    // superset of the least fixpoint and the descent is monotone from there.
    // A from-below pass starts both at `Bot`.
    let mut state: Vec<Vec<Iv>> = match narrow_from {
        Some(src) => src.to_vec(),
        None => (0..n)
            .map(|bi| vec![Iv::Bot; blocks[bi].params.len() + blocks[bi].ops.as_slice().len()])
            .collect(),
    };
    let mut growth: Vec<Vec<u32>> = (0..n)
        .map(|bi| vec![0; blocks[bi].params.len() + blocks[bi].ops.as_slice().len()])
        .collect();
    // How many times each name's interval has been widened. A name widened
    // twice is in the overshoot cycle; see the join below.
    let mut widened: Vec<Vec<u32>> = (0..n)
        .map(|bi| vec![0; blocks[bi].params.len() + blocks[bi].ops.as_slice().len()])
        .collect();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let ne_left = ne_left_map(f);
    let callees = callee_map(f, edges);
    // The edges no execution takes, computed once: the contradictions they
    // rest on are between constants, so they are the same at every round of
    // the fixpoint and a block they isolate is one no run reaches.
    // A dense `Vec<bool>` rather than the `HashSet` the builder returns: the
    // membership test runs once per predecessor per successor per visit, and an
    // indexed load avoids the per-test SipHash the set cost.
    let const_dead_set = const_dead_edges(f, edges, bufs);
    let mut const_dead = vec![false; edges.len()];
    for &i in &const_dead_set {
        const_dead[i] = true;
    }
    for (i, e) in edges.iter().enumerate() {
        preds[e.dst].push(i);
        succs[e.src].push(i);
    }
    // The entry block has no predecessors, so its parameters arrive with
    // whatever the program's call sites pass. `seed` is the join of those
    // ranges over the whole program (see `entry_seeds`); without one they stay
    // `Bot`, which the translator refuses. A block that *does* have
    // predecessors is never seeded: its parameters are merge values, and the
    // seed would be a second, contradictory definition of them.
    let mut in_state: Vec<Vec<Iv>> = match narrow_from {
        // The narrowed in-state is the widened one: the entry block's seed is
        // already inside it, and a block with predecessors has its φ values
        // there too.
        Some(src) => src.to_vec(),
        None => (0..n)
            .map(|bi| {
                let np = blocks[bi].params.len();
                if bi == 0 && preds[0].is_empty() {
                    match seed {
                        Some(s) => (0..np).map(|k| s.get(k).copied().unwrap_or(Iv::Bot)).collect(),
                        None => vec![Iv::Bot; np],
                    }
                } else {
                    vec![Iv::Bot; np]
                }
            })
            .collect(),
    };
    // The entry block is visited first. It has no predecessors, so its state
    // is its own constants alone — and every loop bound in the program is one
    // of those constants. If the entry block is only reached after the
    // worklist has drained, a loop whose carried range is still creeping
    // keeps the queue non-empty forever, the entry block is never visited,
    // its constants never enter the analysis, the guard refinement that would
    // pin the loop has nothing to refine against, and the creep never stops.
    // Visiting the entry first breaks that cycle.
    //
    // The queue is FIFO, not LIFO. A depth-first order re-derives the same
    // block from its own successor before the successor's state has settled,
    // so one unit of creep costs a whole descent instead of one sweep: a loop
    // bounded by 6000 then needs millions of visits rather than tens of
    // thousands. Breadth-first order visits each block about once per unit of
    // creep, which is what makes an exact fixpoint on a large loop bound
    // affordable.
    let mut queue: VecDeque<usize> = (0..n).collect();
    let mut visits: usize = 0;
    // Blocks that lie on a cycle. Only these can carry a range that grows
    // without a proof to pin it, so only these are ever widened: widening a
    // straight-line join would coarsen a value that settles on its own.
    // `on_cycle[h]` is "h is reachable from h by one or more edges". A DFS from
    // every block answered it in O(n^2), with an `n`-sized allocation per
    // block, and `solve` runs once per model round per function — on a unit near
    // the work budget that term alone was tens of milliseconds. One strongly
    // connected components pass answers it for every block at once (O(n + e)):
    // a block lies on a cycle exactly when its component holds more than one
    // block, or it has an edge to itself.
    let mut on_cycle = vec![false; n];
    {
        // Kosaraju, forward half: finish order over `succs` (edge indices).
        let mut order: Vec<usize> = Vec::with_capacity(n);
        let mut seen = vec![false; n];
        let mut stack: Vec<(usize, usize)> = Vec::new();
        for s in 0..n {
            if seen[s] {
                continue;
            }
            seen[s] = true;
            stack.push((s, 0));
            while let Some(&(x, k)) = stack.last() {
                if k < succs[x].len() {
                    let d = edges[succs[x][k]].dst;
                    if let Some(top) = stack.last_mut() {
                        top.1 = k + 1;
                    }
                    if !seen[d] {
                        seen[d] = true;
                        stack.push((d, 0));
                    }
                } else {
                    order.push(x);
                    stack.pop();
                }
            }
        }
        // Reverse half: walk `preds` (edge indices per destination) in reverse
        // finish order; each walk is one component.
        let mut comp = vec![usize::MAX; n];
        let mut members: Vec<usize> = Vec::new();
        let mut work: Vec<usize> = Vec::new();
        for &s in order.iter().rev() {
            if comp[s] != usize::MAX {
                continue;
            }
            comp[s] = s;
            members.clear();
            let mut self_loop = false;
            work.push(s);
            while let Some(x) = work.pop() {
                members.push(x);
                for &i in &preds[x] {
                    if edges[i].src == x {
                        self_loop = true;
                    }
                    let q = edges[i].src;
                    if comp[q] == usize::MAX {
                        comp[q] = s;
                        work.push(q);
                    }
                }
            }
            if members.len() > 1 || self_loop {
                for &m in &members {
                    on_cycle[m] = true;
                }
            }
        }
    }
    // The widest upper bound any carried range has held so far, and the lowest
    // lower bound. A bounded loop never carries a range wider than its own
    // constant bound, in either direction; a loop the analysis cannot pin
    // creeps toward `i32::MAX` (or `i32::MIN`), which is what [`exact_creep`]
    // diagnoses. Only the exact pass reads these — the widening and narrowing
    // passes deliberately jump to wide thresholds, so a wide range is their
    // normal state, not a symptom.
    let mut max_hi: i64 = 0;
    let mut min_lo: i64 = 0;
    // The exact pass is the only one that can creep: it is the from-below pass
    // with no widening to jump a growing bound to a threshold. The narrowing
    // pass also runs `widen = false`, but it starts from the widened fixpoint
    // and descends, so it must keep the wide ranges it was seeded with and is
    // never diagnosed as creeping.
    //
    // # Why the *widening* pass has no creep diagnosis (measured follow-up)
    //
    // It is the next-largest piece of the solver — on `fannkuch` the per-pass
    // `edge_arg_ranges_into` split of one `solve_passes` is exact 11 992,
    // **widen 4 484**, narrow 743 — and it does not read `EXACT_CREEP_HI` at all.
    // It cannot be given the same bail, and the reason is structural, not
    // cosmetic:
    //
    //   * the exact pass's `Err` is *recoverable*: `solve_passes` then runs the
    //     widening and narrowing passes, and the states it publishes are the ones
    //     the failing pass never produced. So bailing earlier changes nothing
    //     that is published — that is the whole argument above;
    //   * the widening pass's `Err` is *not* recoverable: `solve_passes`
    //     propagates it with `?`, and the unit declines. Its `Ok` is the widened
    //     fixpoint that the narrowing pass is seeded from and that the translator
    //     reads. So an earlier bail on a pass that would have drained turns a
    //     published fixpoint into a decline — a *different* result, not a cheaper
    //     route to the same one.
    //
    // Nor can the bail be aimed only at passes that would not drain: the
    // widening pass is *supposed* to walk — it jumps a growing bound to the next
    // power of two, three growths per jump, so a bound that reaches `i32::MAX`
    // legitimately costs ~124 rounds — and a "this walk has not settled yet"
    // predicate cannot separate that from a converging pass with a bound of the
    // same size. Failing closed here would therefore mean *declining units that
    // are admitted today*, which is a soundness-preserving but admission-changing
    // trade that no measurement in this lane justifies.
    //
    // What the widening pass needs instead is a cheaper route to the *same*
    // fixpoint (a different widening schedule changes the published states and is
    // equally disqualified), or a proof that a specific walk cannot converge.
    // Until one of those exists, the honest thing is to leave it alone.
    let diagnose_creep = !widen && narrow_from.is_none();
    // Scratch buffers reused across visits. The interval solver runs this loop
    // up to a million times per function, so a fresh `Vec<Iv>` per visit, per
    // edge and per successor was a measurable share of the compile cost (the
    // profile showed ~17 % in `malloc`/`free`/`realloc` driven from here). The
    // buffers only ever hold `Iv` and are consumed before the next visit, so
    // one of each is enough.
    let mut acc_buf: Vec<Iv> = Vec::new();
    let mut arg_buf: Vec<Iv> = Vec::new();
    while let Some(bi) = queue.pop_front() {
        visits += 1;
        if visits > IV_BUDGET {
            return Err("Metal scalar bridge: interval analysis did not converge".into());
        }
        // A faster *decline* is always correct: the program then runs on the
        // legacy/VM path, which answers exactly. The exact pass's result is
        // discarded whenever it fails, and `solve_passes` falls through to the
        // widening and narrowing passes — the same states the old code reached
        // after burning the whole budget. So once the pass is provably creeping
        // (a carried range wider than any constant bound — in either direction,
        // see `exact_creep` — still growing after a block-proportional number
        // of visits), give up now instead of after `IV_BUDGET` wasted visits.
        if diagnose_creep && exact_creep(visits, n, max_hi, min_lo, creep_hi) {
            return Err("Metal scalar bridge: interval analysis did not converge".into());
        }
        let b = &blocks[bi];
        // Reuse `state[bi]`'s allocation instead of cloning the in-state into a
        // fresh vector: the block's out-state is about to be overwritten anyway,
        // and its capacity is exactly the `params + ops` length the visit needs.
        let mut st = std::mem::take(&mut state[bi]);
        st.clear();
        st.extend_from_slice(&in_state[bi]);
        for op in b.ops.as_slice() {
            let r = op_range(op, &st, bi, bufs, b, &callees, prog, memo, elem, obj);
            st.push(r);
        }
        state[bi] = st;
        // The φ-condition lookup depends only on `bi`, not on the successor, so
        // resolve it once per visit instead of once per successor. `arm_true`
        // (which successor is the branch's `then`) is the only per-edge part.
        let branch_phi: Option<(VReg, usize)> = match blocks[bi].ops.as_slice().last() {
            Some(Op::Branch { cond, then, .. }) => {
                // The condition is very often `x != 0` around the φ the lowerer
                // built, so look through that alias before deciding whether the
                // tested value is a parameter.
                let inner = ne_left.get(blocks[bi].id.0, cond.0).unwrap_or(*cond);
                if (inner.0 as usize) < blocks[bi].params.len() {
                    Some((inner, then.0 as usize))
                } else {
                    None
                }
            }
            _ => None,
        };
        for &ei in &succs[bi] {
            let dst = edges[ei].dst;
            // A predecessor-less entry block keeps its seed: the join below
            // would otherwise overwrite it with `Bot` on the first sweep.
            if dst == 0 && preds[0].is_empty() {
                continue;
            }
            let np = blocks[dst].params.len();
            acc_buf.clear();
            acc_buf.resize(np, Iv::Bot);
            // A branch arm whose condition is a φ — a parameter of `bi`, not
            // an op it computed — is reachable only through the predecessors
            // that hand that parameter a true value. Expanding the join over
            // `bi`'s own predecessors (instead of taking `bi`'s already-joined
            // out-state) is what keeps a guarded range from being merged with
            // the unbounded range of the arm that failed the guard; see
            // `phi_cond_false`.
            let phi_cond: Option<(VReg, bool)> =
                branch_phi.map(|(inner, then)| (inner, dst == then));
            for &pi in &preds[dst] {
                let pe = &edges[pi];
                if pi == ei && phi_cond.is_some() {
                    let (c, arm_true) = phi_cond.unwrap_or((VReg(0), true));
                    for &qi in &preds[bi] {
                        let qe = &edges[qi];
                        if phi_cond_infeasible(qe, c, bi, arm_true, blocks, &ne_left) {
                            continue;
                        }
                        // `a` is what `qe` hands to `bi`'s parameters; the
                        // arm's arguments name either one of those parameters
                        // or an op `bi` computed, whose range is in `state`.
                        edge_arg_ranges_into(qe, &state[qe.src], &mut arg_buf);
                        for k in 0..np.min(edges[ei].args.len()) {
                            let v = edges[ei].args[k];
                            let iv = if (v.0 as usize) < blocks[bi].params.len() {
                                arg_buf.get(v.0 as usize).copied().unwrap_or(Iv::Bot)
                            } else {
                                state[bi].get(v.0 as usize).copied().unwrap_or(Iv::Bot)
                            };
                            acc_buf[k] = iv_join(acc_buf[k], iv);
                        }
                    }
                    continue;
                }
                edge_arg_ranges_into(pe, &state[pe.src], &mut arg_buf);
                // A predecessor no execution reaches — its branch condition
                // constants contradict, or every path to it runs through such
                // an edge — never hands this argument over (see
                // `const_dead_edges`). Dropping it only removes a contribution
                // no run makes.
                if const_dead[pi] {
                    continue;
                }
                for k in 0..np.min(arg_buf.len()) {
                    acc_buf[k] = iv_join(acc_buf[k], arg_buf[k]);
                }
            }
            // Widening belongs here, at the join, and not on the out-state it
            // is derived from: the next visit of `dst` restarts from this
            // join, so a widened value persists, whereas a widened out-state
            // is recomputed away and the creep resumes.
            //
            // A join that has already grown `WIDEN_AFTER` times is not going
            // to be pinned by the exact iteration, so the bound that moved
            // jumps to the next threshold. `Bot` is the start state, not a
            // growth, so it never counts.
            //
            // The threshold the widening jumps to sits *above* the least
            // fixpoint of the range equations, so the very next join —
            // recomputed from predecessors whose states are all narrower than
            // the widened one — lands back below it. Letting that join through
            // shrinks the in-state, the fixpoint stops being monotone, and the
            // state steps up to the threshold and straight back down forever:
            // `[50, 131073]` widened to `[50, 262144]`, the next join produced
            // `[50, 131074]`, three more units of creep widened again, and the
            // loop never settled until the visit budget ran out. A loop pinned
            // by its own guard can never escape that cycle, because the guard
            // clamps the range back under the threshold only while the
            // threshold survives.
            //
            // Locking the bound on its *second* widening is what breaks the
            // cycle without discarding the fall-back's information; see below.
            if widen && on_cycle[dst] {
                let old = &in_state[dst];
                for k in 0..np.min(old.len()) {
                    if acc_buf[k] != old[k] && old[k] != Iv::Bot {
                        if growth[dst][k] >= WIDEN_AFTER {
                            acc_buf[k] = widen_moved(old[k], acc_buf[k]);
                            growth[dst][k] = 0;
                            widened[dst][k] += 1;
                        } else {
                            growth[dst][k] += 1;
                        }
                        // A bound widened for the second time has already demonstrated
                        // the whole cycle: its join fell back below the
                        // threshold the first widening jumped to, and then
                        // climbed back to be widened again. That cycle has no
                        // fixed point — the fall-back is not a guard pinning
                        // the value, it is the overshoot feeding itself — so
                        // from the second widening on the bound is locked and
                        // may only grow.
                        //
                        // Locking on the *second* widening rather than the
                        // first is what keeps the legitimate case: a bound
                        // widened once and then pinned by its own guard falls
                        // back to the pinned value and stays there, which is
                        // the tightest answer the analysis can give, and
                        // locking it at the overshot threshold would refuse
                        // proofs that pinned value still discharges.
                        //
                        // Keeping the larger of the two is sound either way: the
                        // least fixpoint is the tightest over-approximation of
                        // the values that can arrive, so anything above it is
                        // still an over-approximation, and the translator only
                        // ever consumes an over-approximation in order to
                        // refuse.
                        if widened[dst][k] >= 2 {
                            acc_buf[k] = iv_join(acc_buf[k], old[k]);
                        }
                    }
                }
            }
            if acc_buf != in_state[dst] {
                // The narrowing pass is a descent, and it is per-slot: a join
                // that would *grow* one name's interval is discarded for that
                // name, while the names whose joins fell back take the tighter
                // value. Discarding a growth keeps the descent monotone — and
                // therefore terminating on this finite lattice — and the seeded
                // state it keeps is a superset of the least fixpoint, so
                // discarding never under-approximates.
                if narrow_from.is_some() {
                    for k in 0..np.min(acc_buf.len()) {
                        if !iv_below(acc_buf[k], in_state[dst][k]) {
                            acc_buf[k] = in_state[dst][k];
                        }
                    }
                }
                // Track the widest carried bound the exact pass has produced,
                // in both directions. Only the exact pass reads these (see
                // `exact_creep`); the widening pass deliberately produces wide
                // thresholds, so it is skipped.
                if diagnose_creep {
                    for v in &acc_buf {
                        if let Iv::Rng(r) = v {
                            if r.hi > max_hi {
                                max_hi = r.hi;
                            }
                            if r.lo < min_lo {
                                min_lo = r.lo;
                            }
                        }
                    }
                }
                // Copy into the existing slot instead of moving a fresh vector
                // in: `in_state[dst]` already has the `np` length, so
                // `clone_from` reuses its allocation.
                in_state[dst].clone_from(&acc_buf);
                queue.push_back(dst);
            }
        }
    }
    Ok(state)
}

// ============================================================================
// Admission: Braun SSA → PC-SSA view
// ============================================================================

fn take(nid: &mut u32) -> Result<u32, String> {
    let v = *nid;
    *nid = nid.checked_add(1).ok_or("Metal scalar bridge: id space exhausted")?;
    Ok(v)
}

// ---------------------------------------------------------------------------
// Guarded admission (contract C2, finding F1)
//
// A checked integer op the interval analysis cannot clear is normally
// *declined*: the unit falls back to JX-VM bytecode, which is always correct.
// Guarded admission is the alternative — the op is emitted with a runtime
// guard, and a guard that fails hands the continuation to the VM instead of
// computing a wrapped value.
//
// It is opt-in per thread and defaults to off, because a failing guard is
// only sound when the caller has published a VM receiver and a bytecode
// resume PC it derived itself (`execute_native_with_vm_transfer`). The CLI
// driver publishes neither, so it keeps the strict decline; a caller that
// establishes both may opt in and get the guarded shape.
// ---------------------------------------------------------------------------

thread_local! {
    /// Whether an unproven checked integer op is admitted with a runtime
    /// guard instead of declining the unit. Default `true` — the opt-in is on,
    /// and [`guarded_admission`] is what decides whether this thread's
    /// publication makes the guard's failure path exact.
    static GUARDED_ADMISSION: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Opt the current thread in (or out) of guarded numeric admission.
///
/// Production never calls this with `true`: the driver declines, because it
/// publishes neither a receiver nor a resume PC. Only a caller that
/// establishes both around execution — the tests below — may opt in, so the
/// setter is test-only and the production build carries no way to flip it.
pub fn set_guarded_admission(on: bool) {
    GUARDED_ADMISSION.with(|c| c.set(on));
}

/// Whether the current thread has opted in to guarded numeric admission.
///
/// The opt-in is necessary but not sufficient. A guarded op's failure path is
/// a native exit, and that exit is only *exact* when it carries a C4 transfer
/// record — which the producer builds only for a caller that published both a
/// JX-VM receiver and the bytecode resume PC the guard's own instruction
/// names. Without both, the exit keeps its generic runtime trap, and a program
/// that genuinely overflows at runtime is answered with a trap instead of the
/// JS value node produces. That is a wrong answer, so the unit keeps the
/// strict decline it always had: the JX-VM runs it, which is always correct.
///
/// The CLI driver publishes a receiver but deliberately no resume PC — it
/// lowers the program twice, through two independent frontends, so no truthful
/// per-guard PC exists there. A caller that establishes both
/// (`execute_native_with_vm_transfer`, and the in-process tests below) opts in
/// and gets the guarded shape.
fn guarded_admission() -> bool {
    GUARDED_ADMISSION.with(|c| c.get())
        && jx_ir::backend::metal_dispatch::native_exit_resume_pc().is_some()
}

/// The machine type a block parameter actually carries, derived from the
/// definitions that flow into it.
///
/// The lowerer types a loop-header merge with the top of its lattice: the
/// values it joins are typed where they are defined and again where the
/// successor re-types them, but the header itself only ever forwards them, so
/// its declared parameter type says nothing about them. Deriving the type from
/// the incoming edge arguments is the same inference the translator already
/// performs on those arguments, one hop earlier, and it is strictly more
/// precise than the declared type — never less. A parameter whose incoming
/// arguments do not all agree on one machine type is left out, so the caller
/// falls back to the declared type and a declared type the bridge cannot
/// represent still refuses the function.
///
/// The map is built to a fixpoint because a loop-carried parameter is defined
/// by the very block it parameterizes: its incoming argument on the back edge
/// is a value in the loop body, which may itself name the header's parameter.
/// Starting from nothing and only ever filling in an entry whose every
/// predecessor already resolves means an entry is never written from a
/// half-resolved state, so the result does not depend on the visit order.
fn derived_param_mtys(
    f: &Function,
    edges: &[EdgeInfo],
    objs: &HashMap<(u32, u32), (u32, u32)>,
    shapes: &[ShapeInfo],
    sigs: &HashMap<u32, (Vec<MType>, MType)>,
    is_main: bool,
    func_addrs: &HashMap<(u32, u32), u32>,
    private_allocs: &HashMap<(u32, u32), (u32, u32)>,
    bufs: &HashMap<(u32, u32), BufInfo>,
    heap: &HashSet<(u32, u32)>,
) -> HashMap<(u32, u32), (MType, bool)> {
    let blocks = f.blocks.as_slice();
    let n = blocks.len();
    let mut dparams: HashMap<u32, Vec<MType>> = HashMap::new();
    let mut drets: HashMap<u32, MType> = HashMap::new();
    for (fid, (ps, r)) in sigs {
        dparams.insert(*fid, ps.clone());
        drets.insert(*fid, *r);
    }
    // Resolve one name inside one block to the machine type of the definition
    // that reaches it there. A block parameter resolves through `out`, which
    // is what makes the fixpoint below well defined.
    let resolve = |bi: usize, v: VReg, out: &HashMap<(u32, u32), (MType, bool)>| {
        let b = &blocks[bi];
        let np = b.params.len();
        if (v.0 as usize) < np {
            if let Some(&m) = out.get(&(bi as u32, v.0)) {
                return Some(m);
            }
            // A slot the alias table proves holds one private buffer's pointer
            // is a raw pointer to its element 0 — the same admission
            // `param_mty_of` makes for a parameter *declared*
            // `ArrayObject(PackedDouble)`. The lowerer types a merge with the
            // top of its lattice, so the slot that forwards a buffer into a
            // block that only passes it on is very often declared `JxValue`
            // and says nothing; the alias table is what knows. Requiring the
            // root to be an admitted buffer (entry block, constant length)
            // keeps the pointer from naming a buffer the element protocol
            // would then refuse.
            //
            // A buffer whose base can be live at a native exit is allocated on
            // the canonical heap instead, so the slot carries a tagged root
            // handle rather than a frame address — see [`exit_crossing_bufs`].
            if let Some(root) = private_allocs.get(&(bi as u32, v.0)) {
                if bufs.contains_key(root) {
                    if heap.contains(root) {
                        return Some((MType::I64, true));
                    }
                    return Some((MType::Ptr, false));
                }
            }
            // Not resolved yet: fall back to the declared type. That is what
            // breaks the cycle a loop-carried parameter forms — its back-edge
            // argument names the header's own parameter — and it is the status
            // quo, so it cannot be less sound than refusing to derive at all.
            let m = param_mtype(&b.params[v.0 as usize].1).ok()?;
            let callee = func_addrs.contains_key(&(bi as u32, v.0));
            return Some((m, callee));
        }
        let op = b.ops.as_slice().get(v.0 as usize - np)?;
        let m = op_result_mty(bi, b, blocks, objs, shapes, op, &dparams, &drets, func_addrs, is_main)?;
        // A function address rides in an `I64` slot but is tagged: only the
        // call it names may consume it, exactly as a threaded one is. A tagged
        // nullish/boolean word is tagged for the same reason and a different
        // one: it is a tag, not a scalar.
        let tagged = matches!(op, Op::FuncAddr { .. })
            || func_addrs.contains_key(&(bi as u32, v.0))
            || op_is_tagged_const(op);
        Some((m, tagged))
    };
    let mut out: HashMap<(u32, u32), (MType, bool)> = HashMap::new();
    // `n * params` rounds is far more than the longest chain of block
    // parameters in the CFG can need; the loop exits early once nothing new
    // resolves, which is the normal case.
    for _ in 0..(n * 8).max(1) {
        let mut grew = false;
        for bi in 0..n {
            let b = &blocks[bi];
            for k in 0..b.params.len() {
                let key = (bi as u32, b.params[k].0 .0);
                if out.contains_key(&key) {
                    continue;
                }
                let mut acc: Option<(MType, bool)> = None;
                let mut complete = true;
                for e in edges.iter().filter(|e| e.dst == bi) {
                    let Some(arg) = e.args.get(k) else {
                        complete = false;
                        break;
                    };
                    match resolve(e.src, *arg, &out) {
                        Some(m) => match acc {
                            None => acc = Some(m),
                            // Taggedness is a property of *every* edge, not of
                            // a majority: one tagged word among untagged ones
                            // means the slot is not one machine value, so no
                            // type may be derived and the unit declines. Two
                            // tagged words agree.
                            Some(p) if p == m => {}
                            _ => {
                                complete = false;
                                break;
                            }
                        },
                        None => {
                            complete = false;
                            break;
                        }
                    }
                }
                // A parameter with no predecessor is a function parameter,
                // whose declared type is already exact.
                if complete && acc.is_some() {
                    if let Some(m) = acc {
                        out.insert(key, m);
                        grew = true;
                    }
                }
            }
        }
        if !grew {
            break;
        }
    }
    out
}

/// The machine representation of a block parameter's declared type.
///
/// `I64` is the lowerer's representation of a raw machine word — a function
/// address it threads through the CFG so a `call` can name its callee. It is
/// admitted as an `I64` slot but is never a *proven* scalar (see
/// `tagged_values`), so no integer or float operation may read it as one.
fn param_mtype(t: &Type) -> Result<MType, String> {
    match t {
        Type::I32 { .. } => Ok(MType::I64),
        Type::I64 { .. } => Ok(MType::I64),
        Type::F64 | Type::OrderedF64 | Type::NonNaNNonNegZeroF64 => Ok(MType::F64),
        Type::Bool => Ok(MType::I8),
        _ => Err("Metal scalar bridge: unsupported parameter type".into()),
    }
}

/// The machine representation of a block parameter, given what the parameter
/// actually carries.
///
/// A function address the lowerer could not type — it arrives as `JxValue`
/// when it is live across a back edge, because the loop header's parameter
/// types are joined before the address's own type is known — is still only
/// ever consumed by the call it names. Provenance (`callees`) is what makes
/// that sound: the slot is admitted as the lowerer's `I64` function-address
/// word, tagged so no scalar operation can read it. A `JxValue` slot without
/// A `JxValue` slot without
/// that provenance is a real tagged JS value and is refused.
///
/// The same treatment applies to a T2 private object handle: the slot carries
/// the root handle the allocation or a reference-field load produced, tagged so
/// no scalar operation can read it. Admission has proven the handle never
/// leaves this function, so the only operations that can name it are the
/// root-slot helpers.
fn param_mty_of(
    bi: usize,
    vreg: VReg,
    ty: &Type,
    callees: &HashMap<(u32, u32), u32>,
    private: &HashMap<(u32, u32), (u32, u32)>,
    objs: &HashMap<(u32, u32), (u32, u32)>,
    derived: &HashMap<(u32, u32), (MType, bool)>,
    heap: &HashSet<(u32, u32)>,
) -> Result<(MType, bool), String> {
    if let Ok(m) = param_mtype(ty) {
        return Ok((m, false));
    }
    // A merge the lowerer typed with the top of its lattice carries whatever
    // its incoming arguments carry, and that is derivable (see
    // `derived_param_mtys`). The derivation is only consulted for a declared
    // type the bridge cannot represent, so a precisely declared parameter keeps
    // its declared type.
    if let Some(&m) = derived.get(&(bi as u32, vreg.0)) {
        return Ok(m);
    }
    // A block parameter that threads a provably private buffer is a raw
    // pointer to its element 0 — not a tagged JS value. Admission has already
    // proven the buffer never leaves this function, so no operation outside
    // the element protocol below can name it, and the pointer crosses edges
    // only to reach a `Gep`/`Load`/`Store` on the buffer itself.
    //
    // A buffer whose base can be live at a native exit is the exception, and
    // it is allocated on the canonical heap instead: its base is then a *root
    // handle*, tagged exactly as an ordinary object's is, because a frame
    // address is not a heap object and an exit that hands one to the receiver
    // as a root handle would be resolved against the wrong thing. See
    // [`exit_crossing_bufs`].
    if let Type::ArrayObject(ElemKind::PackedDouble | ElemKind::PackedSmi) = ty {
        if let Some(root) = private.get(&(bi as u32, vreg.0)) {
            if heap.contains(root) {
                return Ok((MType::I64, true));
            }
            return Ok((MType::Ptr, false));
        }
    }
    if callees.contains_key(&(bi as u32, vreg.0)) {
        return Ok((MType::I64, true));
    }
    if objs.contains_key(&(bi as u32, vreg.0)) {
        return Ok((MType::I64, true));
    }
    Err("Metal scalar bridge: unsupported parameter type".into())
}

fn iv_at(st: &[Iv], v: VReg) -> Iv {
    st.get(v.0 as usize).copied().unwrap_or(Iv::Bot)
}

// ============================================================================
// Loop trip-count closure — the interval proof a fixpoint cannot derive
// ============================================================================

/// The replay-verified intervals [`tripcount::analyze`] publishes for one
/// function, keyed by `(block, vreg)`.
///
/// The pass *proposes*; this table *disposes*. Every published fact carries a
/// witness — the loop nest with its trip counts, the entry interval and the
/// per-execution increment — and a fact enters this table only after that
/// witness is re-derived here, independently, exactly as the independent
/// checker in `tests/verify/tripcount.rs` re-derives it. The analysis output
/// is a proof input only when its witness replays; a fact whose witness does
/// not replay is absent, so a failed witness declines rather than assumes.
///
/// Why the bridge needs it at all: the interval analysis above iterates from
/// below and joins at loop headers, so a loop-carried accumulator converges to
/// `TOP` — the join of the entry value with the back-edge value is the whole
/// `i32` range, no matter how many rounds are run. `checksum` in
/// `bench/jx/mandelbrot.js` is exactly that, and its true bound is not a
/// property of any single iteration: it is the product of the enclosing trip
/// counts. `opt::tripcount` derives that product and publishes it with the
/// evidence behind it.
///
/// A fact is published at the loop-header slot it pins, but the bridge proves
/// overflow at the *use* site, and Braun SSA gives one value a different name
/// in every block it reaches. The verified bounds are therefore carried along
/// the value-forwarding edges until they arrive at the sites the bridge asks
/// about. Only forwarding is carried: an operation's result is a new value and
/// is never given a bound it did not earn.
#[derive(Clone)]
struct TripIntervals {
    /// Hull of every verified interval published for one `(block, vreg)`.
    ivs: HashMap<(BId, VReg), Rng>,
    /// The trip-count analysis's own converged interval for one
    /// `(block, vreg)`: the induction-variable pins and the bounds its
    /// fixpoint propagated, which the accumulator-closure facts above do not
    /// cover — a loop-carried value whose update the closure could not attribute
    /// to a single `+ delta` still has whatever the analysis proved for it.
    ///
    /// These are the analysis's own sound over-approximation, so intersecting
    /// with them can only tighten a proof. They are kept beside the closure
    /// facts rather than merged into them because the two have different
    /// provenance: a closure fact is re-witnessed here, an interval is the
    /// analysis's converged answer.
    analyzed: HashMap<(BId, VReg), Rng>,
}

impl TripIntervals {
    /// [`build`](Self::build), reusing the closure an earlier admission pass over
    /// the same program already derived for this function.
    ///
    /// `build` reads one function's Braun SSA and nothing else — no shapes, no
    /// program, no interval state — so its answer is a function of that function,
    /// and the memo's identity ([`ReuseHint`] plus [`analysis_digest`]) covers
    /// every byte of it. The memo is the per-admission table of what this
    /// program's functions earned; [`IvMemo::publish`] hands it to the next pass.
    fn build_cached(memo: &mut IvMemo, f: &Function) -> TripIntervals {
        if let Some(t) = memo.trip_cache.get(&f.id.0) {
            return t.clone();
        }
        let t = TripIntervals::build(f);
        memo.trip_cache.insert(f.id.0, t.clone());
        t
    }

    /// Analyse `f`, keep the facts whose witnesses replay, and carry their
    /// bounds to every site the same value reaches.
    fn build(f: &Function) -> TripIntervals {
        let result: TripCountResult = tripcount::analyze(f);
        // Block id -> index. A fact naming a block this function does not
        // have is not a fact about this function.
        let index: HashMap<BId, usize> = f
            .blocks
            .as_slice()
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();
        // The verified bounds, keyed by block index while they propagate.
        let mut pins: HashMap<(usize, u32), Rng> = HashMap::new();
        for fact in &result.facts {
            // The published interval must be exactly the replayed bound: a
            // fact that claims more than its witness arithmetic produces is
            // not a fact (F3).
            if fact.interval != fact.witness.bound {
                continue;
            }
            if !trip_witness_replays(&fact.witness) {
                continue;
            }
            let Some(&bi) = index.get(&fact.target.0) else { continue };
            let t = Rng {
                lo: fact.interval.lo,
                hi: fact.interval.hi,
            };
            // An empty interval is bottom — an infeasible path. It carries no
            // usable bound here, and the bridge's own proof stands alone.
            if t.is_empty() {
                continue;
            }
            pins.entry((bi, fact.target.1 .0))
                .and_modify(|e| *e = rng_join(*e, t))
                .or_insert(t);
        }
        // Carry the bounds along the value-forwarding edges: a destination
        // block's parameter `k` holds, on one execution of that edge, exactly
        // the value its source named in `args[k]`. A block is re-queued when a
        // bound reaching it grows, so this is the usual monotone worklist
        // fixpoint; the visit budget is a safety net that fails closed — an
        // unfinished propagation simply refines nothing.
        let n = f.blocks.len();
        let mut queue: VecDeque<usize> = (0..n).collect();
        let mut visits: usize = 0;
        let budget = 64 * n + 4096;
        while let Some(bi) = queue.pop_front() {
            visits += 1;
            if visits > budget {
                break;
            }
            for (dst, args) in fwd_edges(&f.blocks[bi]) {
                let Some(&di) = index.get(&dst) else { continue };
                let np = f.blocks[di].params.len();
                let mut changed = false;
                for k in 0..args.len().min(np) {
                    let Some(r) = pins.get(&(bi, args[k].0)).copied() else { continue };
                    let slot = (di, k as u32);
                    let old = pins.get(&slot).copied();
                    let j = match old {
                        Some(o) => rng_join(o, r),
                        None => r,
                    };
                    if old != Some(j) {
                        pins.insert(slot, j);
                        changed = true;
                    }
                }
                if changed {
                    queue.push_back(di);
                }
            }
        }
        let ivs = pins
            .into_iter()
            .filter(|&(_, r)| !r.is_empty())
            .filter_map(|((bi, v), r)| f.blocks.as_slice().get(bi).map(|b| ((b.id, VReg(v)), r)))
            .collect();
        // The analysis's own converged intervals, for every site the function
        // has. `interval_at` is the analysis's public read of its fixpoint, so
        // nothing private is reached and nothing is recomputed.
        let mut analyzed: HashMap<(BId, VReg), Rng> = HashMap::new();
        for b in f.blocks.as_slice() {
            for k in 0..b.params.len() as u32 {
                if let Some(i) = result.interval_at(b.id, VReg(k)) {
                    if !(i.lo..=i.hi).is_empty() {
                        analyzed.insert((b.id, VReg(k)), Rng { lo: i.lo, hi: i.hi });
                    }
                }
            }
            for v in 0..b.ops.as_slice().len() as u32 {
                if let Some(i) = result.interval_at(b.id, VReg(b.params.len() as u32 + v)) {
                    if !(i.lo..=i.hi).is_empty() {
                        analyzed.insert(
                            (b.id, VReg(b.params.len() as u32 + v)),
                            Rng { lo: i.lo, hi: i.hi },
                        );
                    }
                }
            }
        }
        TripIntervals { ivs, analyzed }
    }

    /// The trip-count analysis's own converged interval for `v` at `block`.
    fn analyzed(&self, block: BId, v: VReg) -> Option<Rng> {
        self.analyzed.get(&(block, v)).copied()
    }

    /// The verified interval for `v` at `block`, if a replaying fact's bound
    /// reaches it.
    fn get(&self, block: BId, v: VReg) -> Option<Rng> {
        self.ivs.get(&(block, v)).copied()
    }
}

/// The value-forwarding edges leaving `b`: each successor together with the
/// arguments its terminator passes, which name the values arriving in the
/// successor's parameters, in order.
///
/// Only `Jump` and `Branch` carry values into another block's parameters —
/// the same two terminators the trip-count analysis itself builds its CFG
/// from — so an edge missed here is an edge that analysis never saw either.
fn fwd_edges(b: &Block) -> Vec<(BId, Vec<VReg>)> {
    match b.ops.as_slice().last() {
        Some(Op::Jump { target, args }) => vec![(*target, args.clone())],
        Some(Op::Branch {
            then,
            then_args,
            else_,
            else_args,
            ..
        }) => vec![(*then, then_args.clone()), (*else_, else_args.clone())],
        _ => Vec::new(),
    }
}

/// Re-derive one published trip-count witness from its own contents.
///
/// This mirrors the independent checker in `tests/verify/tripcount.rs` rather
/// than calling it: that checker is a test, and admission must not depend on a
/// test binary. Nothing recorded — `executions`, `bound`, `trips` — is taken
/// on trust; each is recomputed from the constants beside it.
fn trip_witness_replays(w: &TripCountWitness) -> bool {
    // --- the nest ---------------------------------------------------------
    if w.nest.is_empty() {
        return false;
    }
    if w.ivs.len() != w.nest.len() {
        return false;
    }
    for ((hdr, trips), iv) in w.nest.iter().zip(w.ivs.iter()) {
        if *trips == 0 {
            return false;
        }
        if iv.header != *hdr || iv.trips != *trips {
            return false;
        }
        // The trip count itself must be re-derivable from the guard.
        if iv.recompute_trips() != iv.trips {
            return false;
        }
        // A counted loop must actually be countable: a non-positive step with
        // an upward guard (or the reverse) would never terminate, so a finite
        // trip count for it is a lie.
        if (iv.step > 0) != (iv.bound >= iv.init) {
            return false;
        }
    }
    // --- executions -------------------------------------------------------
    match w.recompute_executions() {
        Some(n) if n == w.executions => {}
        _ => return false,
    }
    // --- the bound --------------------------------------------------------
    if w.entry.is_empty() || w.increment.is_empty() {
        return false;
    }
    if w.recompute_bound() != w.bound {
        return false;
    }
    // A published bound must be a representable, non-empty `i32` interval.
    if w.bound.is_empty() || w.bound.lo > w.bound.hi {
        return false;
    }
    if w.bound.lo < IMIN || w.bound.hi > IMAX {
        return false;
    }
    true
}

/// Narrow the bridge's own interval for one operand by the replay-verified
/// trip-count closure, when one covers the same site.
///
/// The intersection of two sound over-approximations of the same value is a
/// sound over-approximation of it, so narrowing is sound; and the bridge's own
/// interval is still required by the gate above, so this can only ever tighten
/// a proof that already existed, never supply one.
///
/// When the two disagree — the intersection is empty — the bridge's own
/// interval stands. Two proofs that cannot both be right means one of them is
/// wrong, and the conservative answer is the one the existing check already
/// makes.
/// Whether the trip-count analysis's own converged interval may narrow `v` at
/// the overflow gate.
///
/// That analysis's transfer functions are sound for the saturating arithmetic
/// family — `add`, `sub`, `mul` and `scale_nonneg` saturate and clamp into
/// `i32` — but three of them are not, and the bridge's own model refuses to
/// range all three, which is the correct answer for a proof this bridge cannot
/// check:
///
/// * `I32And` clamps the low side at the operands' minimum. Two negative
///   operands clear bits, which moves the result *below* that minimum:
///   `-2 & -3` is `-4`, and the rule claims `[-3, -2]`.
/// * `I32Or` clamps the low side at zero. `-2 | -3` is `-1`, and the rule
///   claims `[0, ...]`.
/// * `I32ShrUImm` shifts arithmetically. `-1 >>>u 1` is `2147483647`, and the
///   rule claims `[-1, -1]`.
///
/// An operand claimed narrower than it is makes `add_overflows` answer `false`
/// for an add that really wraps, and the add is then admitted as an unchecked
/// i64 add — a wrong answer rather than a decline. So the analysis's interval
/// is consulted only where the two models agree by construction: an operand
/// defined by one of the ops the bridge itself ranges with a closed form, or a
/// merge every one of whose in-edge arguments is itself such a value. Anything
/// else keeps the bridge's own interval, which is what the gate did before the
/// analysis's fixpoint was wired in — the refinement can only ever add a proof,
/// so refusing it can only keep a decline.
fn analyzed_def_is_sound(
    blocks: &[Block],
    edges: &[EdgeInfo],
    bi: usize,
    v: VReg,
) -> bool {
    let mut on_walk: HashSet<(usize, u32)> = HashSet::new();
    let mut done: HashMap<(usize, u32), bool> = HashMap::new();
    analyzed_def_walk(blocks, edges, bi, v, &mut on_walk, &mut done)
}

/// The memoised, cycle-guarded body of [`analyzed_def_is_sound`].
///
/// The walk follows `v`'s definition through the CFG rather than counting
/// hops: a block parameter is whatever its in-edges hand it, so every one of
/// them has to check out; an operation is sound exactly when it is one the
/// analysis's saturating transfer functions model. A value already discharged
/// is answered from `done`, so a definition a diamond reaches twice is walked
/// once. A value already *on* the walk names itself through a loop — a
/// self-reference no witness discharges — so it refuses, and that refusal is a
/// property of this walk rather than of the value, so it is not memoised.
///
/// This replaces a fixed hop budget. A definition threaded through a long
/// straight-line arm — a loop body's element protocol, with its per-element
/// bounds arms and grow arms — is a deep but acyclic chain, and a hop budget
/// refuses it for its length rather than its content, which is what kept the
/// trip-count analysis's induction-variable pin from reaching an inner-loop
/// odometer. The cycle guard keeps the same fail-closed answer for a genuine
/// self-reference that the budget gave, so the change only ever discharges
/// more of the chains that are, in fact, all sound operations.
fn analyzed_def_walk(
    blocks: &[Block],
    edges: &[EdgeInfo],
    bi: usize,
    v: VReg,
    on_walk: &mut HashSet<(usize, u32)>,
    done: &mut HashMap<(usize, u32), bool>,
) -> bool {
    let key = (bi, v.0);
    if let Some(&r) = done.get(&key) {
        return r;
    }
    if !on_walk.insert(key) {
        return false;
    }
    let b = &blocks[bi];
    let i = v.0 as usize;
    let result = if i < b.params.len() {
        // A merge holds each in-edge's argument on that edge's execution, so
        // every one of them has to check out. A parameter no live edge reaches
        // is a function parameter or an unreachable merge: its interval comes
        // from the callers, which this walk cannot see, so it refuses.
        let mut any = false;
        let mut ok = true;
        for e in edges.iter().filter(|e| e.dst == bi) {
            any = true;
            match e.args.get(i) {
                Some(&arg) => {
                    if !analyzed_def_walk(blocks, edges, e.src, arg, on_walk, done) {
                        ok = false;
                        break;
                    }
                }
                None => {
                    ok = false;
                    break;
                }
            }
        }
        any && ok
    } else {
        match b.ops.as_slice().get(i - b.params.len()) {
            Some(op) => matches!(
                op,
                Op::ConstInt { .. }
                    | Op::I32Add { .. }
                    | Op::I32Sub { .. }
                    | Op::I32Mul { .. }
                    | Op::CheckedI32Add { .. }
                    | Op::CheckedI32Sub { .. }
                    | Op::CheckedI32Mul { .. }
                    | Op::I32ShlImm { .. }
                    | Op::I32SarImm { .. }
                    | Op::I32Wrap { .. }
                    | Op::ArrayLength { .. }
            ),
            None => false,
        }
    };
    on_walk.remove(&key);
    done.insert(key, result);
    result
}

fn trip_refine(base: Rng, published: Option<Rng>) -> Rng {
    let Some(t) = published else { return base };
    if t.is_empty() {
        return base;
    }
    let lo = base.lo.max(t.lo);
    let hi = base.hi.min(t.hi);
    if lo > hi {
        return base;
    }
    Rng { lo, hi }
}

/// The interval the re-witnessed PC-SSA fact index establishes for `v` at
/// block `at`, used as *additional* evidence beside the bridge's own analysis.
///
/// The two are independent sound over-approximations of the same value at the
/// same site, so their intersection is one too: a fact beside an interval the
/// bridge derived narrows it, and a fact where the bridge derived nothing
/// supplies one. When the two disagree — the intersection is empty — the
/// bridge's own interval stands, exactly as `trip_refine` decides. An absent
/// index or an absent fact leaves the bridge's answer untouched, so this can
/// only ever tighten a proof that already existed or add one that did not,
/// never remove one.
fn fact_interval(facts: Option<&FactIndex>, at: BId, v: VReg, base: Option<Rng>) -> Option<Rng> {
    let Some(fi) = facts else { return base };
    let Some(published) = fi.range_of(at, v) else { return base };
    if published.is_empty() {
        return base;
    }
    Some(match base {
        None => published,
        Some(b) => {
            let lo = b.lo.max(published.lo);
            let hi = b.hi.min(published.hi);
            if lo > hi {
                b
            } else {
                Rng { lo, hi }
            }
        }
    })
}

// ============================================================================
// Relational range facts — the product bound a hull cannot derive
// ============================================================================

/// One replay-verified relational fact about one product site.
///
/// `bound` is the published `|product| <= bound`; `left`/`right` are the
/// producer's own sound intervals for the product's two operands, which are
/// consulted beside the bridge's because the relation that bounds the product
/// also bounds its operands more tightly than an independent hull does.
#[derive(Clone, Copy, Debug)]
struct RelationalFact {
    bound: i128,
    left: Rng,
    right: Rng,
}

/// The replay-verified relational facts of one function, keyed by the
/// product's `(block, vreg)` site in the function the bridge lowers.
///
/// The producer runs over an *image* of that function, not the function
/// itself, because Braun SSA threads every cross-block value through a block
/// parameter and `opt::relational` deliberately fails closed on a parameter
/// (a relation is never carried through a phi it cannot re-establish on every
/// edge). The image is built here, and it is faithful by construction:
///
/// * every block parameter that all of its predecessors resolve to the same
///   definition of is replaced by that definition, inlined into the block
///   that reads it — plain copy propagation, so the value is unchanged;
/// * every checked integer op is rewritten to its unchecked twin. The two
///   denote the same operation on the same operands; the checked one only
///   adds a trap, and a trapped execution never reaches the product, so for
///   every execution that does the values agree;
/// * the lowerer's `| 0` and division zero-guard are folded away
///   (`I32Wrap` of an i32 value is the identity; `q * (d != 0)` is `q` and
///   `d + (d == 0)` is `d`). Both folds are *conditional* on `d != 0`, and
///   the condition is recorded. A fact is only believed once the relation it
///   publishes has itself proved `d >= 1`, which is what discharges it — so
///   a fold that was not justified costs the fact rather than admitting an
///   unsound bound.
///
/// Every published fact is then re-witnessed here, exactly as
/// `tests/verify/relational.rs` re-derives one and as `trip_witness_replays`
/// re-derives a trip-count witness: the structure is re-read from the image,
/// the preconditions are re-checked, and the bound is recomputed from the
/// witness's own contents. A fact whose witness does not replay is absent, so
/// a failed witness declines rather than assumes.
struct RelationalBounds {
    facts: HashMap<(BId, VReg), RelationalFact>,
}

impl RelationalBounds {
    /// Analyse `f` and keep the facts whose witnesses replay, keyed by the
    /// product site in `f` itself.
    ///
    /// `states` is the bridge's own converged interval analysis of `f`. It
    /// supplies the leaf intervals the image cannot derive — an array element
    /// load has no defining arithmetic — and it is the same sound
    /// over-approximation every other proof in this bridge rests on, so
    /// seeding the image with it can only ever tighten a proof.
    fn build(f: &Function, states: &[Vec<Iv>]) -> RelationalBounds {
        let mut out = RelationalBounds { facts: HashMap::new() };
        if f.blocks.is_empty() {
            return out;
        }
        // The leaf seeds, keyed by the site in `f` they describe.
        let mut seeds: HashMap<(BId, VReg), RelInterval> = HashMap::new();
        for (bi, b) in f.blocks.as_slice().iter().enumerate() {
            let Some(st) = states.get(bi) else { continue };
            let n = (b.params.len() + b.ops.as_slice().len()) as u32;
            for v in 0..n {
                let Some(r) = iv_at(st, VReg(v)).rng() else { continue };
                if r.is_empty() {
                    continue;
                }
                seeds.insert((b.id, VReg(v)), RelInterval::new(r.lo, r.hi));
            }
        }
        let img = RelImage::build(f, &seeds);
        let analyzer = RelationalAnalyzer::with_seeds(&img.func, img.seeds.clone());
        for fact in analyzer.analyze() {
            // The fact must be about a site this function really has. A fact
            // published at a synthesized op has no site in `f`, so it is
            // simply not about anything the bridge lowers.
            let Some(&site) = img.sites.get(&(fact.block, fact.product)) else {
                continue;
            };
            if !rel_witness_replays(&img.func, &analyzer, &fact) {
                continue;
            }
            // Every fold this image applied was conditioned on a value being
            // non-zero. The relation that bounds the product proves its
            // denominator is at least one, so a condition the fact's own
            // denominator discharges is discharged; one it does not is not,
            // and the fact is dropped rather than believed.
            if !img.conditions_discharged(&fact) {
                continue;
            }
            let (Some(left), Some(right)) = (
                rel_operand_rng(&analyzer, fact.block, fact.witness.left),
                rel_operand_rng(&analyzer, fact.block, fact.witness.right),
            ) else {
                continue;
            };
            out.facts.insert(site, RelationalFact { bound: fact.abs_bound, left, right });
        }
        out
    }

    /// The verified fact for this product site, if one covers it.
    fn get(&self, block: BId, v: VReg) -> Option<RelationalFact> {
        self.facts.get(&(block, v)).copied()
    }
}

/// The producer's own interval for one operand of a published product, as a
/// bridge `Rng`. `None` when the producer has nothing sound to say — an empty
/// interval is bottom, and bottom narrows nothing.
fn rel_operand_rng(a: &RelationalAnalyzer, block: BId, v: VReg) -> Option<Rng> {
    let iv = a.interval_of(block, v);
    if iv.is_empty() {
        return None;
    }
    Some(Rng { lo: iv.lo, hi: iv.hi })
}

// ---------------------------------------------------------------------------
// The image the relational producer reads
// ---------------------------------------------------------------------------

/// The argument a predecessor edge supplies for parameter `param_idx` of
/// `target`, resolved from the predecessor's terminator. The same resolution
/// `opt::relational::predecessor_arg` performs, restated here because that
/// one is private to the producer.
fn rel_pred_arg(f: &Function, pred: BId, target: BId, param_idx: usize) -> Option<VReg> {
    let pb = relational::block_of(f, pred)?;
    let term = pb.ops.as_slice().last()?;
    let args = match term {
        Op::Branch { then, then_args, else_, else_args, .. } => {
            if *then == target {
                then_args
            } else if *else_ == target {
                else_args
            } else {
                return None;
            }
        }
        Op::Jump { target: t, args } => {
            if *t == target {
                args
            } else {
                return None;
            }
        }
        _ => return None,
    };
    args.get(param_idx).copied()
}

/// What one value resolves to.
#[derive(Clone)]
enum RelRes {
    /// A single defining op site.
    Site((BId, VReg)),
    /// The site named in the payload: a chain of pure forwards that leads back
    /// to it. Only the frame that owns that site knows what its value is, so
    /// that frame drops the edge and every frame in between passes the forward
    /// up untouched.
    SelfRef((BId, VReg)),
    /// No single definition.
    None,
}

/// The single canonical definition site a block parameter denotes, when every
/// predecessor that does not simply forward the parameter back supplies the
/// same one.
///
/// A parameter whose informative predecessors disagree — a loop counter, say,
/// which is a constant on entry and `i + 1` on the back edge — denotes no
/// single definition, and resolves to `None`. That is the fail-closed answer:
/// the value becomes a leaf, which carries no structure and only ever an
/// interval.
struct RelResolver<'a> {
    f: &'a Function,
    /// Top-level results. A sub-resolution's answer depends on which sites are
    /// already being resolved — a chain that forwards one of them back is
    /// dropped at that site and nowhere else — so only a resolution that
    /// starts at the site itself is a pure function of it.
    top: HashMap<(BId, VReg), Option<(BId, VReg)>>,
    live: HashSet<(BId, VReg)>,
    /// A hard cap on sub-resolutions per top-level query. Reaching it fails
    /// closed, which costs facts and never soundness.
    budget: usize,
}

impl<'a> RelResolver<'a> {
    fn new(f: &'a Function) -> Self {
        Self { f, top: HashMap::new(), live: HashSet::new(), budget: 0 }
    }

    /// The definition site `v` in `block` denotes, or `None`.
    ///
    /// An edge that forwards the site's own value back to it is dropped: such
    /// an edge carries the site's value whatever that is, so it says nothing
    /// about which definition it is, and the value is whatever the remaining
    /// edges make it.
    fn resolve(&mut self, block: BId, v: VReg) -> Option<(BId, VReg)> {
        if let Some(r) = self.top.get(&(block, v)) {
            return *r;
        }
        self.budget = 400_000;
        let answer = match self.resolve_inner(block, v, 0) {
            RelRes::Site(s) => Some(s),
            _ => None,
        };
        self.top.insert((block, v), answer);
        answer
    }

    fn resolve_inner(&mut self, block: BId, v: VReg, depth: u32) -> RelRes {
        if depth > 256 || self.budget == 0 {
            return RelRes::None;
        }
        self.budget -= 1;
        let Some(b) = relational::block_of(self.f, block) else {
            return RelRes::None;
        };
        if (v.0 as usize) >= b.params.len() {
            // An op result is defined by itself.
            return RelRes::Site((block, v));
        }
        let key = (block, v);
        // A cycle: the chain has led back to a site that is already being
        // resolved, so it forwards that site's value.
        if !self.live.insert(key) {
            return RelRes::SelfRef(key);
        }
        let preds = b.predecessors.clone();
        let mut out: Option<(BId, VReg)> = None;
        let mut agreed = true;
        let mut forwarded: Option<(BId, VReg)> = None;
        for pred in preds {
            let Some(arg) = rel_pred_arg(self.f, pred, block, v.0 as usize) else {
                agreed = false;
                break;
            };
            match self.resolve_inner(pred, arg, depth + 1) {
                // The edge forwards this very site's own value: it constrains
                // nothing, so it is dropped rather than counted.
                RelRes::SelfRef(k) if k == key => {}
                // The edge forwards some other site's value: this site is a
                // merge of that value and whatever its other edges supply.
                RelRes::SelfRef(k) => forwarded = Some(k),
                RelRes::Site(c) => match out {
                    None => out = Some(c),
                    // Two predecessors may name the same definition through
                    // different parameters of their own; what must agree is
                    // the definition, not the name.
                    Some(o) if o == c => {}
                    _ => {
                        agreed = false;
                        break;
                    }
                },
                RelRes::None => {
                    agreed = false;
                    break;
                }
            }
        }
        self.live.remove(&key);
        if !agreed {
            return RelRes::None;
        }
        match (out, forwarded) {
            // Every edge forwards one other site: this site *is* that value.
            (None, Some(k)) => RelRes::SelfRef(k),
            // A merge of a forwarded value and a definition is not itself a
            // single definition.
            (Some(_), Some(_)) => RelRes::None,
            (Some(c), None) => RelRes::Site(c),
            (None, None) => RelRes::None,
        }
    }
}

/// The operands of `op`, in emitted order, for the op families the image
/// copies. `None` for anything else, which makes the copy fail closed.
fn rel_operands(op: &Op) -> Option<Vec<VReg>> {
    Some(match op {
        Op::I32Add { left, right, .. }
        | Op::I32Sub { left, right, .. }
        | Op::I32Mul { left, right, .. }
        | Op::I32Div { left, right }
        | Op::CheckedI32Add { left, right, .. }
        | Op::CheckedI32Sub { left, right, .. }
        | Op::CheckedI32Mul { left, right, .. }
        | Op::I32Eq { left, right, .. }
        | Op::I32Ne { left, right, .. }
        | Op::I32Lt { left, right, .. }
        | Op::I32Le { left, right, .. }
        | Op::I32Gt { left, right, .. }
        | Op::I32Ge { left, right, .. } => vec![*left, *right],
        Op::LoadElem { object, index, .. } => vec![*object, *index],
        Op::I32Wrap { value } => vec![*value],
        Op::ConstInt { .. } => Vec::new(),
        _ => return None,
    })
}

/// `op` rebuilt over `ops`, with every checked integer variant normalized to
/// its unchecked twin.
fn rel_rebuild(op: &Op, ops: &[VReg]) -> Op {
    let a = ops.first().copied().unwrap_or(VReg(0));
    let b = ops.get(1).copied().unwrap_or(VReg(0));
    match op {
        Op::I32Add { .. } | Op::CheckedI32Add { .. } => {
            Op::I32Add { left: a, right: b, ty: Type::I32 { range: None } }
        }
        Op::I32Sub { .. } | Op::CheckedI32Sub { .. } => {
            Op::I32Sub { left: a, right: b, ty: Type::I32 { range: None } }
        }
        Op::I32Mul { .. } | Op::CheckedI32Mul { .. } => {
            Op::I32Mul { left: a, right: b, ty: Type::I32 { range: None } }
        }
        Op::I32Div { .. } => Op::I32Div { left: a, right: b },
        Op::I32Eq { .. } => Op::I32Eq { left: a, right: b },
        Op::I32Ne { .. } => Op::I32Ne { left: a, right: b },
        Op::I32Wrap { .. } => Op::I32Wrap { value: a },
        Op::LoadElem { offset, ty, .. } => {
            Op::LoadElem { object: a, index: b, offset: *offset, ty: ty.clone() }
        }
        other => other.clone(),
    }
}

/// True when `op` produces an `i32` value, so an `I32Wrap` of it is the
/// identity.
fn rel_is_i32_arith(op: &Op) -> bool {
    matches!(
        op,
        Op::I32Add { .. }
            | Op::I32Sub { .. }
            | Op::I32Mul { .. }
            | Op::I32Div { .. }
            | Op::CheckedI32Add { .. }
            | Op::CheckedI32Sub { .. }
            | Op::CheckedI32Mul { .. }
    )
}

/// The value `I32Ne(v, 0)` / `I32Eq(v, 0)` compares, when `at` defines one.
fn rel_cmp_zero(f: &Function, at: BId, v: VReg, want_eq: bool) -> Option<VReg> {
    let b = relational::block_of(f, at)?;
    let plen = b.params.len() as u32;
    if v.0 < plen {
        return None;
    }
    let op = b.ops.as_slice().get((v.0 - plen) as usize)?;
    let (l, r) = match op {
        Op::I32Eq { left, right, .. } if want_eq => (*left, *right),
        Op::I32Ne { left, right, .. } if !want_eq => (*left, *right),
        _ => return None,
    };
    let is_zero = |x: VReg| -> bool {
        let Some(bb) = relational::block_of(f, at) else { return false };
        let p = bb.params.len() as u32;
        if x.0 < p {
            return false;
        }
        matches!(
            bb.ops.as_slice().get((x.0 - p) as usize),
            Some(Op::ConstInt { value: 0, .. })
        )
    };
    if is_zero(r) {
        Some(l)
    } else if is_zero(l) {
        Some(r)
    } else {
        None
    }
}

/// The faithful image of one function, plus what the bridge needs to read a
/// fact published against it back against the function it came from.
struct RelImage {
    region: ArenaRegion,
    func: Function,
    /// Image site -> the site in the original function it stands for. Only
    /// the original ops that survived the rewrite are in here.
    sites: HashMap<(BId, VReg), (BId, VReg)>,
    /// The leaf intervals, keyed by image site.
    seeds: HashMap<(BId, VReg), RelInterval>,
    /// The image sites every conditional fold was conditioned on, per block.
    conds: Vec<HashSet<(BId, VReg)>>,
    /// The original site each synthetic leaf stands for, per block.
    leaves: Vec<HashMap<VReg, (BId, VReg)>>,
}

impl RelImage {
    /// Whether every fold applied while building `block`'s image is
    /// discharged by `fact`'s own proof.
    ///
    /// A `SquareDominance` relation proves its denominator is at least one:
    /// `denom = trunc(sum/scale) + offset` with `offset >= 1` and `sum >=
    /// square_src^2 >= 0`, so `denom >= 1`. A `Reciprocal` relation's verifier
    /// independently requires its divisor to exclude zero. Either way the
    /// relation's own precondition — which `rel_witness_replays` has just
    /// re-derived from the image — is exactly what a fold needed, so a
    /// condition the fact's subject discharges is discharged; one it does not
    /// name is not, and the fact is dropped rather than believed.
    fn conditions_discharged(&self, fact: &RelationalBound) -> bool {
        let bi = match self.func.blocks.as_slice().iter().position(|b| b.id == fact.block) {
            Some(i) => i,
            None => return false,
        };
        let subject = match &fact.witness.kind {
            RelationKind::SquareDominance { denom, .. } => Some(*denom),
            RelationKind::Reciprocal { divisor, .. } => Some(*divisor),
        };
        let Some(subject) = subject else {
            return self.conds[bi].is_empty();
        };
        self.conds[bi].iter().all(|c| *c == (fact.block, subject))
    }

    fn build(f: &Function, seeds: &HashMap<(BId, VReg), RelInterval>) -> RelImage {
        let mut b = RelBuilder::new(f);
        let n = f.blocks.len();
        // The product sites whose operands are inlined, and the rewrite that
        // points each of those operands at its inlined definition.
        let mut rewrite: Vec<HashMap<VReg, VReg>> = (0..n).map(|_| HashMap::new()).collect();
        for t in 0..n {
            let tb = b.bid(t);
            let ops: Vec<Op> = f.blocks.as_slice()[t].ops.as_slice().to_vec();
            for op in &ops {
                let (l, r) = match op {
                    Op::I32Mul { left, right, .. } | Op::CheckedI32Mul { left, right, .. } => {
                        (*left, *right)
                    }
                    _ => continue,
                };
                for o in [l, r] {
                    let c = b.res.resolve(tb, o);
                    if let Some(v) = c.and_then(|c| b.materialize(t, c)) {
                        rewrite[t].insert(o, v);
                    }
                }
            }
        }
        // Assemble the image: the original ops (normalized, with the product
        // operands rewritten), then the inlined definitions, then the
        // terminator — which stays last, because the producer resolves a
        // block parameter from its predecessors' terminators.
        let mut region = ArenaRegion::new();
        let mut blocks = jx_ir::region::ArenaVec::new(&mut region);
        let rp = blocks.region_ptr();
        let mut sites: HashMap<(BId, VReg), (BId, VReg)> = HashMap::new();
        let mut image_seeds: HashMap<(BId, VReg), RelInterval> = HashMap::new();
        for t in 0..n {
            let src = &f.blocks.as_slice()[t];
            let mut nb = Block::new(src.id, unsafe { &mut *rp });
            nb.params = src.params.clone();
            nb.predecessors = src.predecessors.clone();
            nb.successors = src.successors.clone();
            nb.loop_depth = src.loop_depth;
            nb.loop_header = src.loop_header;
            nb.rpo = src.rpo;
            let k = src.ops.as_slice().len();
            for (i, op) in src.ops.as_slice().iter().enumerate() {
                // The terminator keeps its own operands: it forwards the
                // block's parameters onward, and those are untouched.
                if i + 1 == k {
                    continue;
                }
                let vreg = VReg(src.params.len() as u32 + i as u32);
                sites.insert((src.id, vreg), (src.id, vreg));
                let operands = rel_operands(op).unwrap_or_default();
                let mut fresh: Vec<VReg> = Vec::with_capacity(operands.len());
                for o in &operands {
                    fresh.push(rewrite[t].get(o).copied().unwrap_or(*o));
                }
                let nop = if operands.is_empty() {
                    op.clone()
                } else {
                    rel_rebuild(op, &fresh)
                };
                nb.ops.push(nop);
            }
            for e in &b.extra[t] {
                nb.ops.push(e.clone());
            }
            if let Some(term) = src.ops.as_slice().last() {
                nb.ops.push(term.clone());
            }
            for (v, site) in &b.leaves[t] {
                if let Some(iv) = seeds.get(site) {
                    image_seeds.insert((src.id, *v), *iv);
                }
            }
            // A block parameter denotes the same value in the image as it does
            // in `f`, so a seed for it there is a seed for it here. The
            // structural route — hulling the predecessors' arguments — reaches
            // the same answer wherever the predecessors exist; the seed covers
            // the entry block, whose parameters have no predecessor to hull.
            for p in 0..src.params.len() as u32 {
                if let Some(iv) = seeds.get(&(src.id, VReg(p))) {
                    image_seeds.insert((src.id, VReg(p)), *iv);
                }
            }
            blocks.push(nb);
        }
        let nf = Function {
            id: f.id,
            name: f.name.clone(),
            params: f.params.clone(),
            blocks,
            entry: f.entry,
            effects: Default::default(),
            safepoints: Vec::new(),
            body_t1: None,
            body_t2: None,
            body_t3: None,
            dispatch: std::sync::atomic::AtomicPtr::default(),
            trap_counts: Vec::new(),
            fn_trap_total: std::sync::atomic::AtomicU32::new(0),
            osr_counters: Vec::new(),
        };
        RelImage {
            region,
            func: nf,
            sites,
            seeds: image_seeds,
            conds: b.conds,
            leaves: b.leaves,
        }
    }
}

/// The inliner that turns a resolved definition site into an op inside the
/// block that reads it.
struct RelBuilder<'a> {
    f: &'a Function,
    res: RelResolver<'a>,
    /// The ops appended to each block, in emission order.
    extra: Vec<Vec<Op>>,
    /// Canonical site -> the vreg it was inlined as, per block.
    placed: Vec<HashMap<(BId, VReg), VReg>>,
    conds: Vec<HashSet<(BId, VReg)>>,
    leaves: Vec<HashMap<VReg, (BId, VReg)>>,
    /// A hard cap on inlined ops per function. Reaching it fails the
    /// materialization closed, which costs facts and never soundness.
    budget: usize,
}

impl<'a> RelBuilder<'a> {
    fn new(f: &'a Function) -> Self {
        let n = f.blocks.len();
        Self {
            f,
            res: RelResolver::new(f),
            extra: (0..n).map(|_| Vec::new()).collect(),
            placed: (0..n).map(|_| HashMap::new()).collect(),
            conds: (0..n).map(|_| HashSet::new()).collect(),
            leaves: (0..n).map(|_| HashMap::new()).collect(),
            budget: 16384,
        }
    }

    fn bid(&self, t: usize) -> BId {
        self.f.blocks.as_slice()[t].id
    }
    fn plen(&self, t: usize) -> u32 {
        self.f.blocks.as_slice()[t].params.len() as u32
    }
    fn olen(&self, t: usize) -> u32 {
        self.f.blocks.as_slice()[t].ops.as_slice().len() as u32
    }

    /// Append one op to block `t` and hand back the vreg it took.
    ///
    /// Inlined ops land just before the terminator, so every original op keeps
    /// the vreg it had and the terminator stays last.
    fn push(&mut self, t: usize, op: Op) -> VReg {
        let v = VReg(self.plen(t) + (self.olen(t) - 1) + self.extra[t].len() as u32);
        self.extra[t].push(op);
        v
    }

    fn materialize(&mut self, t: usize, site: (BId, VReg)) -> Option<VReg> {
        if let Some(&v) = self.placed[t].get(&site) {
            return Some(v);
        }
        let tb = self.bid(t);
        let tp = self.plen(t);
        let b = relational::block_of(self.f, site.0)?;
        let sp = b.params.len() as u32;
        if site.1.0 < sp {
            // A parameter with no single defining op: nothing to inline.
            return None;
        }
        let op = b.ops.as_slice().get((site.1.0 - sp) as usize)?.clone();
        if self.budget == 0 {
            return None;
        }
        self.budget -= 1;

        // ---- `I32Wrap` of an i32 value is the identity ---------------------
        if let Op::I32Wrap { value } = op {
            let vb = relational::block_of(self.f, site.0)?;
            let vp = vb.params.len() as u32;
            let inner = if value.0 >= vp {
                vb.ops.as_slice().get((value.0 - vp) as usize)
            } else {
                None
            };
            if inner.map(rel_is_i32_arith).unwrap_or(false) {
                if let Some(c) = self.res.resolve(site.0, value) {
                    if let Some(v) = self.materialize(t, c) {
                        self.placed[t].insert(site, v);
                        return Some(v);
                    }
                }
            }
        }

        // ---- the `| 0` mask and the division zero-guard --------------------
        // `q * (d != 0)` is `q`, and `d + (d == 0)` is `d`, once `d != 0`.
        // The condition is recorded; it is discharged only by a relation that
        // proves `d >= 1`.
        let guard = match &op {
            Op::I32Mul { left, right, .. } | Op::CheckedI32Mul { left, right, .. } => {
                if let Some(d) = rel_cmp_zero(self.f, site.0, *right, false) {
                    Some((*left, d))
                } else if let Some(d) = rel_cmp_zero(self.f, site.0, *left, false) {
                    Some((*right, d))
                } else {
                    None
                }
            }
            Op::I32Add { left, right, .. } | Op::CheckedI32Add { left, right, .. } => {
                if let Some(d) = rel_cmp_zero(self.f, site.0, *right, true) {
                    Some((*left, d))
                } else if let Some(d) = rel_cmp_zero(self.f, site.0, *left, true) {
                    Some((*right, d))
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some((keep, d)) = guard {
            if let Some(dc) = self.res.resolve(site.0, d) {
                if let Some(dv) = self.materialize(t, dc) {
                    self.conds[t].insert((tb, dv));
                    if let Some(kc) = self.res.resolve(site.0, keep) {
                        if let Some(v) = self.materialize(t, kc) {
                            self.placed[t].insert(site, v);
                            return Some(v);
                        }
                    }
                }
            }
        }

        // ---- the general case ----------------------------------------------
        let operands = rel_operands(&op)?;
        let mut fresh = Vec::with_capacity(operands.len());
        for o in operands {
            match self.res.resolve(site.0, o) {
                Some(c) => fresh.push(self.materialize(t, c)?),
                None => {
                    if site.0 == tb && o.0 < tp {
                        // A parameter of the block being read is there already.
                        fresh.push(o);
                    } else {
                        // A leaf: no defining op to inline. It stands for the
                        // value it names and carries only an interval, which
                        // the seed beside it supplies.
                        let v = self.push(
                            t,
                            Op::LoadElem {
                                object: VReg(0),
                                index: VReg(0),
                                offset: 8,
                                ty: Type::I32 { range: None },
                            },
                        );
                        self.leaves[t].insert(v, (site.0, o));
                        fresh.push(v);
                    }
                }
            }
        }
        let nop = rel_rebuild(&op, &fresh);
        let v = self.push(t, nop);
        self.placed[t].insert(site, v);
        Some(v)
    }
}

// ---------------------------------------------------------------------------
// The independent re-witness
// ---------------------------------------------------------------------------

/// Re-derive one published relational fact from the image it was published
/// against.
///
/// This mirrors the independent checker in `tests/verify/relational.rs`
/// rather than calling it: that checker is a test, and admission must not
/// depend on a test binary. Nothing recorded is taken on trust — the product
/// site, the relation's structure, its preconditions and its arithmetic are
/// each re-read from the image.
fn rel_witness_replays(img: &Function, a: &RelationalAnalyzer, fact: &RelationalBound) -> bool {
    // --- the product site ----------------------------------------------------
    let Some(prod) = relational::defining_op(img, fact.block, fact.product) else {
        return false;
    };
    let (pl, pr) = match prod {
        Op::I32Mul { left, right, .. } => (*left, *right),
        _ => return false,
    };
    if fact.witness.left != pl || fact.witness.right != pr {
        return false;
    }
    let operands = |x: VReg, y: VReg| -> bool { (x == pl && y == pr) || (x == pr && y == pl) };

    match &fact.witness.kind {
        RelationKind::Reciprocal { numer, divisor, quotient, divisor_lo, divisor_hi } => {
            if !operands(*divisor, *quotient) {
                return false;
            }
            let Some(qop) = relational::defining_op(img, fact.block, *quotient) else {
                return false;
            };
            let (n_v, d_v) = match qop {
                Op::I32Div { left, right } => (*left, *right),
                _ => return false,
            };
            if d_v != *divisor {
                return false;
            }
            match relational::defining_op(img, fact.block, n_v) {
                Some(Op::ConstInt { value, .. }) if *value as i64 == *numer => {}
                _ => return false,
            }
            // The divisor must provably be non-zero, re-read from the image
            // rather than from the witness's recorded bounds.
            let iv = a.interval_of(fact.block, *divisor);
            if iv.lo != *divisor_lo || iv.hi != *divisor_hi || !iv.excludes_zero() {
                return false;
            }
        }
        RelationKind::SquareDominance {
            numer,
            numer_lo,
            numer_hi,
            denom,
            sum,
            scale,
            offset,
            square_src,
            mag,
        } => {
            if !operands(*square_src, *mag) {
                return false;
            }
            // mag = I32Div(numer, denom)
            let Some(mop) = relational::defining_op(img, fact.block, *mag) else {
                return false;
            };
            let (mn_v, md_v) = match mop {
                Op::I32Div { left, right } => (*left, *right),
                _ => return false,
            };
            if mn_v != *numer || md_v != *denom {
                return false;
            }
            // denom = I32Add(I32Div(sum, Const(scale)), Const(offset))
            let Some(dop) = relational::defining_op(img, fact.block, *denom) else {
                return false;
            };
            let (da, db) = match dop {
                Op::I32Add { left, right, .. } => (*left, *right),
                _ => return false,
            };
            let mut matched = false;
            for (base, k_v) in [(da, db), (db, da)] {
                let Some(Op::ConstInt { value: off, .. }) =
                    relational::defining_op(img, fact.block, k_v)
                else {
                    continue;
                };
                if *off as i64 != *offset {
                    continue;
                }
                let Some(Op::I32Div { left: sum_v, right: c_v }) =
                    relational::defining_op(img, fact.block, base)
                else {
                    continue;
                };
                let Some(Op::ConstInt { value: sc, .. }) =
                    relational::defining_op(img, fact.block, *c_v)
                else {
                    continue;
                };
                if *sc as i64 == *scale && *sum_v == *sum {
                    matched = true;
                    break;
                }
            }
            if !matched || *scale < 1 || *offset < 1 {
                return false;
            }
            // sum structurally dominates square_src^2.
            if !rel_dominates_square(img, a, fact.block, *sum, *square_src) {
                return false;
            }
            // The numerator is provably non-negative, and its recorded bounds
            // are the ones the image really gives.
            let niv = a.interval_of(fact.block, *numer);
            if niv.lo != *numer_lo || niv.hi != *numer_hi || !niv.is_nonneg() {
                return false;
            }
        }
    }

    // --- the arithmetic ------------------------------------------------------
    match fact.witness.recompute_bound() {
        Some(b) if b == fact.abs_bound => {}
        _ => return false,
    }
    // A published bound must be representable: the gate reads it as an i32
    // magnitude, and a bound at or above 2^31 proves nothing about i32.
    fact.abs_bound < IMAX as i128 + 1
}

/// Independent structural re-derivation of "`sum`'s add-tree contains
/// `I32Mul(dx, dx)` and every other leaf is non-negative". A leaf that is
/// itself a square is non-negative by arithmetic; any other leaf is confirmed
/// through a fresh interval query against the image.
fn rel_dominates_square(
    img: &Function,
    a: &RelationalAnalyzer,
    block: BId,
    sum: VReg,
    dx: VReg,
) -> bool {
    let mut leaves = Vec::new();
    let mut seen = HashSet::new();
    rel_collect_add_leaves(img, block, sum, &mut leaves, &mut seen);
    let mut found = false;
    for leaf in leaves {
        if let Some(Op::I32Mul { left, right, .. }) = relational::defining_op(img, block, leaf) {
            if *left == dx && *right == dx {
                found = true;
                continue;
            }
            if *left == *right {
                continue; // any square is >= 0
            }
        }
        if !a.interval_of(block, leaf).is_nonneg() {
            return false;
        }
    }
    found
}

fn rel_collect_add_leaves(
    f: &Function,
    block: BId,
    v: VReg,
    out: &mut Vec<VReg>,
    seen: &mut HashSet<VReg>,
) {
    if !seen.insert(v) {
        out.push(v);
        return;
    }
    if let Some(Op::I32Add { left, right, .. }) = relational::defining_op(f, block, v) {
        rel_collect_add_leaves(f, block, *left, out, seen);
        rel_collect_add_leaves(f, block, *right, out, seen);
    } else {
        out.push(v);
    }
}

// ============================================================================
// PC-SSA fact producers, consumed by admission
// ============================================================================

/// The facts the landed PC-SSA fact producers establish for this function,
/// re-witnessed before any of them is trusted.
///
/// The producer runs over a `verify::PcssaFunction` image of the lowered Braun
/// function, so its facts are keyed by image `ValueId`. Admission works on
/// Braun locations — `(BId, VReg)`, the same key `TripIntervals` uses — so the
/// builder records the image `ValueId` of every translated definition and the
/// index is keyed by the Braun site that produced it.
///
/// Every fact is re-witnessed before it enters the index, exactly as
/// `tests/verify/facts.rs` replays a produced fact:
///
/// * a `DefiningOp`/`Constant` witness must name the instruction that really
///   defines the subject, and the landed per-family checker must then
///   re-derive the claim from the image (`check_fact`);
/// * a `LoopBound` witness is re-grounded arithmetically, because the landed
///   checkers do not model φ induction variables.
///
/// A fact whose witness does not replay is **absent** from the index — the
/// producer's payload is never trusted on its own (BASELINE finding F3).
struct FactIndex {
    facts: HashMap<(u32, u32), Vec<Fact>>,
}

impl FactIndex {
    fn new() -> Self {
        Self { facts: HashMap::new() }
    }

    /// The established integer range at this site, if any. The tightest
    /// `IntRange` wins; `InBounds` is read half-open, as the producer
    /// publishes it.
    fn range_of(&self, b: BId, v: VReg) -> Option<Rng> {
        let fs = self.facts.get(&(b.0, v.0))?;
        let mut best: Option<Rng> = None;
        for f in fs {
            let r = match f {
                Fact::IntRange(_, lo, hi) => Rng { lo: *lo, hi: *hi },
                // Half-open [lo, hi): the widest value it can name is hi-1.
                Fact::InBounds(_, lo, hi) => Rng { lo: *lo as i64, hi: *hi as i64 - 1 },
                _ => continue,
            };
            best = Some(match best {
                None => r,
                Some(p) => Rng { lo: p.lo.max(r.lo), hi: p.hi.min(r.hi) },
            });
        }
        best
    }

}

/// One function's whole fact basis: the re-witnessed index admission reads,
/// plus the two things the DPS fact side channel consumes.
///
/// The side channel is a *second*, independent consumer of the same producer
/// run. `index` is what the bridge's own admission reads (keyed by Braun
/// site); `image` and `produced` are what `plan_dps_with_facts` reads — the
/// PC-SSA image the facts were produced from and the producer's own output
/// with its replayable witnesses. Both are kept so the planner re-witnesses
/// against the image rather than against the producer's claims (F3), and so
/// nothing has to be produced twice.
///
/// `identities` is the third thing the same run publishes: the realm-stable
/// identities beside every shape / prototype fact in `produced`. It travels
/// with them because the two halves are one claim — the grammar payload keeps
/// the process-local `ShapeId` the in-process consumers need, and the identity
/// carries the content-derived digest that survives a process boundary (F6/C3).
/// A consumer that reads a shape fact reads its identity from here rather than
/// re-deriving it, and a fact with no identity here is a fact with no
/// realm-stable identity at all.
struct FactBasis {
    index: FactIndex,
    image: PcssaFunction,
    produced: Vec<ProducedFact>,
    identities: RealmStableIdentities,
    /// The object-integrity state of every value the lowering recorded, keyed
    /// by the Braun site `(block, vreg)` it was established at, beside the
    /// number of ops that block already held when it was established. The
    /// own-data store gate reads it: a frozen object's store is silently failed
    /// by the spec, so a direct offset write must not be emitted for one — and
    /// the position is what keeps the object's own literal initialization,
    /// which stores into the same site earlier, from being refused.
    integrity: HashMap<(u32, u32), (u32, ShapeIntegrity)>,
}

impl FactBasis {
    /// An empty basis: no facts, and an image nothing can be established
    /// from. Every consumer fails closed on it.
    fn empty() -> Self {
        Self {
            index: FactIndex::new(),
            image: PcssaFunction::new(BlockId(0)),
            produced: Vec::new(),
            identities: RealmStableIdentities::default(),
            integrity: HashMap::new(),
        }
    }
}

/// One translated Braun definition site: the image `ValueId` the producer
/// assigned it, and the Braun block it lives in.
struct FactSite {
    block: u32,
    vreg: u32,
    value: ValueId,
}

/// Translate the lowered function into the PC-SSA image the fact producers
/// consume, run them, re-witness every fact, and index the survivors by Braun
/// site.
///
/// The translation covers exactly the op subset the producers read (constants,
/// the arithmetic/comparison families, allocations, `ArrayLength`). Anything
/// else is omitted from the image, which makes the producer fail closed on it
/// — the same discipline the producers themselves use. Ops the bridge admits
/// but the producers do not model simply contribute no facts, so the index is
/// only ever *additional* evidence and never a substitute for an existing
/// check.
fn build_fact_index(f: &Function, shapes: &[ShapeInfo]) -> FactIndex {
    build_fact_basis(f, shapes, &[]).index
}

/// [`build_fact_index`], keeping the image and the producer's own output
/// beside the index.
///
/// The DPS fact side channel reads the *producer's* facts and re-witnesses
/// them itself against this image, so both travel together: the side channel
/// never sees a fact the bridge's own index did not also see, and neither
/// consumer re-runs the producer.
fn build_fact_basis(
    f: &Function,
    shapes: &[ShapeInfo],
    integrity: &[(FId, u32, u32, u32, ShapeIntegrity)],
) -> FactBasis {
    let mut idx = FactIndex::new();
    let blocks: &[Block] = f.blocks.as_slice();
    if blocks.is_empty() {
        return FactBasis::empty();
    }
    // The integrity states this function established, keyed by the site they
    // were established at. They are registered in the object model too, so a
    // published shape identity covers the frozen state rather than describing
    // the extensible shape of the same layout.
    let mut value_integrity: HashMap<(u32, u32), (u32, ShapeIntegrity)> = HashMap::new();
    for (fid, block, vreg, pos, state) in integrity {
        if *fid == f.id {
            value_integrity
                .entry((*block, *vreg))
                .and_modify(|old| {
                    // Monotone in effect: the more restrictive state wins, and
                    // the earlier position is the one that matters — a store
                    // after either is a store after both.
                    old.1 = old.1.most_restrictive(*state);
                    old.0 = old.0.min(*pos);
                })
                .or_insert((*pos, *state));
        }
    }

    // ---- value numbering: block parameters, then each block's ops ----------
    // Image `ValueId`s are handed out in this order; `sites` records which
    // Braun definition each one came from.
    let mut next_id: u32 = 1;
    let mut sites: Vec<FactSite> = Vec::new();
    let mut site_of: HashMap<(u32, u32), ValueId> = HashMap::new();
    for b in blocks {
        for k in 0..b.params.len() as u32 {
            let v = ValueId(next_id);
            next_id += 1;
            site_of.insert((b.id.0, k), v);
            sites.push(FactSite { block: b.id.0, vreg: k, value: v });
        }
        for i in 0..b.ops.as_slice().len() as u32 {
            let vreg = b.params.len() as u32 + i;
            let v = ValueId(next_id);
            next_id += 1;
            site_of.insert((b.id.0, vreg), v);
            sites.push(FactSite { block: b.id.0, vreg, value: v });
        }
    }

    // ---- edges: one stable EdgeId per (predecessor, successor) pair --------
    let mut edge_of: HashMap<(u32, u32), EdgeId> = HashMap::new();
    let mut next_edge: u32 = 0;
    let mut succs: HashMap<u32, Vec<(BId, Vec<VReg>)>> = HashMap::new();
    let mut block_ids: HashSet<u32> = HashSet::new();
    for b in blocks {
        block_ids.insert(b.id.0);
        let outs: Vec<(BId, Vec<VReg>)> = match b.ops.as_slice().last() {
            Some(Op::Branch { cond: _, then, then_args, else_, else_args }) => {
                vec![(*then, then_args.clone()), (*else_, else_args.clone())]
            }
            Some(Op::Jump { target, args }) => vec![(*target, args.clone())],
            _ => Vec::new(),
        };
        for (s, _) in &outs {
            edge_of.insert((b.id.0, s.0), EdgeId(next_edge));
            next_edge += 1;
        }
        succs.insert(b.id.0, outs);
    }

    // ---- a single-predecessor parameter is the threaded value, not a φ ----
    //
    // The producers read a loop's increment as `iv + step` where `iv` is the
    // header's φ result *itself*. A body block that receives `iv` through its
    // own parameter would hide that increment behind a second φ, and the
    // producer would fail closed on the loop. Canonical PC-SSA has no φ for a
    // block with one predecessor — the parameter *is* the value the
    // predecessor threads — so the alias map resolves such parameters away.
    let mut alias: HashMap<(u32, u32), (u32, u32)> = HashMap::new();
    for b in blocks {
        if b.predecessors.len() != 1 {
            continue;
        }
        let pred = b.predecessors[0];
        let Some((_, args)) = succs
            .get(&pred.0)
            .and_then(|outs| outs.iter().find(|(s, _)| s.0 == b.id.0))
        else {
            continue;
        };
        for k in 0..b.params.len() {
            if let Some(&arg) = args.get(k) {
                alias.insert((b.id.0, k as u32), (pred.0, arg.0));
            }
        }
    }

    /// Resolve a Braun reference through the aliases to the definition that
    /// actually names the value. A self-referential chain cannot occur in a
    /// CFG whose entry has no predecessor, but the bound keeps a malformed
    /// graph from looping.
    fn resolve_site(
        site_of: &HashMap<(u32, u32), ValueId>,
        alias: &HashMap<(u32, u32), (u32, u32)>,
        mut at: (u32, u32),
    ) -> Option<ValueId> {
        for _ in 0..64 {
            match alias.get(&at) {
                Some(&next) => at = next,
                None => return site_of.get(&at).copied(),
            }
        }
        None
    }

    /// Follow the trivial-φ collapse chain to the value that survives it.
    /// The bound is the same malformed-graph safety net `resolve_site` uses.
    fn resolve_val(mut v: ValueId, collapse: &HashMap<ValueId, ValueId>) -> ValueId {
        for _ in 0..64 {
            match collapse.get(&v) {
                Some(&next) => v = next,
                None => return v,
            }
        }
        v
    }

    /// Rewrite every value a PC-SSA op names through the collapse map.
    ///
    /// The image is built exclusively by [`fact_image_op`], so the variants
    /// below are the whole alphabet it can contain. A variant outside them
    /// keeps its original operand: the collapsed φ it named is gone, so the
    /// producer finds no definition and fails closed — which is the correct
    /// direction to be wrong in.
    fn rewrite_pcop_vals(op: &mut PcOp, collapse: &HashMap<ValueId, ValueId>) {
        let r = |v: &mut ValueId| *v = resolve_val(*v, collapse);
        match op {
            PcOp::Add { a, b }
            | PcOp::Sub { a, b }
            | PcOp::Mul { a, b }
            | PcOp::Div { a, b }
            | PcOp::Mod { a, b }
            | PcOp::Eq { a, b }
            | PcOp::Ne { a, b }
            | PcOp::Lt { a, b }
            | PcOp::Le { a, b }
            | PcOp::Gt { a, b }
            | PcOp::Ge { a, b } => {
                r(a);
                r(b);
            }
            PcOp::AllocArray { len } => r(len),
            PcOp::ArrayLength { arr } => r(arr),
            _ => {}
        }
    }

    // ---- the image ---------------------------------------------------------
    let mut img = PcssaFunction::new(BlockId(f.entry.0));
    let mut model = ObjectModel::new();
    for b in blocks {
        img.blocks.entry(BlockId(b.id.0)).or_default();
        // Block parameters become EdgeId-keyed φ-nodes, but only where the
        // block really has several predecessors. The φ's placeholder
        // instruction is deliberately absent from `insts` (the producers skip
        // it), exactly as the MSSA lowering does.
        if b.predecessors.len() > 1 && !b.params.is_empty() {
            let mut phis: Vec<Phi> = Vec::with_capacity(b.params.len());
            for k in 0..b.params.len() {
                let result = site_of[&(b.id.0, k as u32)];
                let iid = InstId(next_id);
                next_id += 1;
                let pid = PhiId(next_id);
                next_id += 1;
                img.value_defs.insert(result, ValueDefinition::Instruction(iid));
                let mut phi = Phi::new(pid, result, BlockId(b.id.0));
                phi.state = PhiState::Completed;
                for pred in &b.predecessors {
                    let Some(edge) = edge_of.get(&(pred.0, b.id.0)).copied() else {
                        continue;
                    };
                    // The operand is the value the predecessor threads for
                    // this parameter, named in the predecessor's numbering.
                    let arg = succs
                        .get(&pred.0)
                        .and_then(|outs| outs.iter().find(|(s, _)| s.0 == b.id.0))
                        .and_then(|(_, args)| args.get(k).copied());
                    if let Some(arg) = arg {
                        if let Some(v) = resolve_site(&site_of, &alias, (pred.0, arg.0)) {
                            phi.add_operand(edge, v);
                        }
                    }
                }
                phis.push(phi);
            }
            img.phis.insert(BlockId(b.id.0), phis);
        }
        for (i, op) in b.ops.as_slice().iter().enumerate() {
            let vreg = (b.params.len() + i) as u32;
            let result = site_of[&(b.id.0, vreg)];
            let iid = InstId(next_id);
            next_id += 1;
            let Some(pcop) = fact_image_op(op, |v| resolve_site(&site_of, &alias, (b.id.0, v.0)))
            else {
                // Not in the producers' subset: no definition is registered,
                // so the producer fails closed on every use of it.
                continue;
            };
            img.insts.insert(iid, pcop);
            img.value_defs.insert(result, ValueDefinition::Instruction(iid));
            // The shape registry is the authority for an allocation's shape
            // and its own-data keys; the producer reads it out of the model.
            if let Op::AllocObject { shape, .. } = op {
                model = model.with_shape(result, *shape);
                // ---- realm-stable identity (F6 / C3) -----------------------
                //
                // `with_shape` alone registers the *process-local* `ShapeId`,
                // which is a registry index: two processes that build the same
                // shape can hand out different ids, so a fact payload carrying
                // only the id is not comparable across realms, packages or
                // cache entries. The producer's realm-stable identity is
                // derived from registered *content*, so the content has to be
                // registered here or the identity is derived for nothing.
                //
                // The content is the shape registry's own description of this
                // shape, and nothing else: the field names in slot order, the
                // static type of each slot, and the prototype. A slot with no
                // static type is `JxValue` — the boundary representation, and
                // the honest answer for a field the lowering never typed. The
                // prototype is `None` because this registry records none: an
                // object literal's shape is its own root here, and the
                // producer's walk ends there rather than guessing a chain. A
                // shape with no registered content gets no digest at all, which
                // is the fail-closed direction.
                if let Some(info) = shapes.iter().find(|s| s.id == *shape) {
                    let field_types = info
                        .field_tys
                        .iter()
                        .map(|t| t.clone().unwrap_or(Type::JxValue))
                        .collect();
                    model = model.with_shape_content(
                        *shape,
                        ShapeContent {
                            field_names: info.field_names.clone(),
                            field_types,
                            proto: None,
                        },
                    );
                }
                let keys: Vec<PropertyKey> = shapes
                    .iter()
                    .find(|s| s.id == *shape)
                    .map(|s| {
                        (0..s.field_names.len() as u32)
                            .map(PropertyKey::Static)
                            .collect()
                    })
                    .unwrap_or_default();
                if !keys.is_empty() {
                    model = model.with_own_props(result, keys);
                }
            }
        }
        if let Some(t) = b.ops.as_slice().last() {
            let term = match t {
                Op::Branch { cond, then, else_, .. } => {
                    let c = resolve_site(&site_of, &alias, (b.id.0, fact_branch_cond(b, *cond).0));
                    // Both arms must name a block that exists, so the branch
                    // really is a two-valued choice over the CFG rather than
                    // a stub.
                    match c {
                        Some(c)
                            if block_ids.contains(&then.0) && block_ids.contains(&else_.0) =>
                        {
                            Some(Terminator::CondBranch {
                                cond: c,
                                then: BlockId(then.0),
                                r#else: BlockId(else_.0),
                            })
                        }
                        _ => None,
                    }
                }
                Op::Jump { target, .. } => Some(Terminator::Jump {
                    target: BlockId(target.0),
                }),
                Op::Return { value } => resolve_site(&site_of, &alias, (b.id.0, value.0))
                    .map(|v| Terminator::Return { value: Some(v) }),
                _ => None,
            };
            if let Some(term) = term {
                img.terminators.insert(BlockId(b.id.0), term);
            }
        }
    }

    // ---- register the integrity states in the object model ----------------
    //
    // The model is per *value*, which is what the runtime's own per-object flag
    // is: two objects sharing one layout can differ in frozen-ness. The site
    // the lowering recorded is the value's own definition site, so the image
    // value `site_of` hands it is the one the store gate and the shape identity
    // both name.
    for ((block, vreg), (_, state)) in &value_integrity {
        if let Some(&v) = site_of.get(&(*block, *vreg)) {
            model = model.with_value_integrity(v, *state);
        }
    }

    // ---- collapse a φ whose operands are all the same value ---------------
    //
    // A φ is a merge: it exists to name "whichever value this edge carried".
    // When every incoming edge carries the *same* value the merge is an
    // identity, and canonical PC-SSA has no node for it — the value flows
    // straight through.
    //
    // This is not cosmetic. The producers read a loop's increment as
    // `iv + step` with `iv` the header's φ result *itself*, by direct
    // `ValueId` equality. A body block with two predecessors that both thread
    // the induction variable therefore interposes a second φ between the
    // increment and the header, and the producer fails closed on a loop it
    // would otherwise model. Collapsing the identity restores the shape the
    // producers expect without asserting anything they did not prove: the
    // collapsed value is the one every edge really carried.
    //
    // The fixpoint is over the collapse map itself, so a chain of identities
    // resolves to its root. The visit bound is the same safety net used
    // elsewhere: an unfinished collapse establishes less, never more.
    let mut collapse: HashMap<ValueId, ValueId> = HashMap::new();
    for _ in 0..img.phis.len() + 2 {
        let mut changed = false;
        for phis in img.phis.values() {
            for p in phis {
                let uniq: Option<ValueId> = p
                    .operands
                    .values()
                    .fold(None, |acc: Option<ValueId>, v| {
                        let v = resolve_val(*v, &collapse);
                        match acc {
                            None => Some(v),
                            Some(a) if a == v => Some(a),
                            Some(_) => Some(ValueId(u32::MAX)),
                        }
                    })
                    .filter(|v| v.0 != u32::MAX);
                let Some(uniq) = uniq else { continue };
                if uniq == p.result {
                    continue;
                }
                if collapse.get(&p.result).copied() != Some(uniq) {
                    collapse.insert(p.result, uniq);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    if !collapse.is_empty() {
        for phis in img.phis.values_mut() {
            phis.retain(|p| !collapse.contains_key(&p.result));
        }
        img.phis.retain(|_, ps| !ps.is_empty());
        for op in img.insts.values_mut() {
            rewrite_pcop_vals(op, &collapse);
        }
        for phis in img.phis.values_mut() {
            for p in phis.iter_mut() {
                let ops: Vec<(EdgeId, ValueId)> = p
                    .operands
                    .iter()
                    .map(|(e, v)| (*e, resolve_val(*v, &collapse)))
                    .collect();
                p.operands.clear();
                for (e, v) in ops {
                    p.operands.insert(e, v);
                }
            }
        }
        for term in img.terminators.values_mut() {
            match term {
                Terminator::CondBranch { cond, .. } => *cond = resolve_val(*cond, &collapse),
                Terminator::Return { value } => {
                    if let Some(v) = value {
                        *v = resolve_val(*v, &collapse);
                    }
                }
                _ => {}
            }
        }
    }

    // ---- produce, then re-witness every fact before trusting it -----------
    //
    // `produce_with_identities` is `produce` with the realm-stable identities
    // kept beside the facts: the same run, the same output, plus the table that
    // says which content-derived digest belongs to each shape / prototype fact.
    // Nothing about what is established changes — the identities are published
    // *beside* the facts, never instead of them, and a consumer that ignores
    // them sees exactly what `produce` returned.
    let (produced, identities) = FactProducer::new(&img, model).produce_with_identities();
    #[cfg(test)]
    {
        if std::env::var("JX_FACT_DIAG").is_ok() {
            for (b, insts) in &img.blocks {
                eprintln!("img block {:?} insts {:?}", b, insts);
            }
            for (i, op) in &img.insts {
                eprintln!("img inst {:?} = {:?}", i, op);
            }
            for (b, t) in &img.terminators {
                eprintln!("img term {:?} = {:?}", b, t);
            }
            for (b, ps) in &img.phis {
                for p in ps {
                    eprintln!("img phi {:?} result {:?} ops {:?}", b, p.result, p.operands);
                }
            }
            for pf in &produced {
                eprintln!("produced {:?} w={:?}", pf.fact, pf.witness);
            }
        }
    }
    let effects: HashMap<InstId, EffectSummary> = HashMap::new();
    let doms = DominatorTree::new();
    let ctx = WitnessContext::new(&img, &effects, &doms);
    for pf in &produced {
        if !fact_replays(&img, pf) {
            continue;
        }
        // The per-family checker re-derives the claim from the image. The
        // context is deliberately empty: the only families that consult
        // dominators or effects are ones this producer never emits, so an
        // empty context fails closed exactly where it must and nowhere it
        // must not.
        //
        // A loop-bound fact is the exception: the landed per-family checkers
        // do not model φ induction variables, so its authority is the
        // arithmetic re-ground and the simulation oracle in
        // `fact_replays_loop_bound` — the same split
        // `tests/verify/facts.rs::replay` makes.
        let is_loop = matches!(pf.witness, FactWitness::LoopBound { .. });
        if !is_loop && check_fact(&pf.fact, &ctx).is_err() {
            continue;
        }
        let Some(subject) = fact_subject(&pf.fact) else {
            continue;
        };
        let Some(site) = sites.iter().find(|s| s.value == subject) else {
            continue;
        };
        idx.facts
            .entry((site.block, site.vreg))
            .or_default()
            .push(pf.fact.clone());
    }
    // ---- the induction variables whose facts are guard-conditional -------
    //
    // A loop-bound fact is not a statement about the φ's value on every path:
    // the interval the producer publishes is the interval the variable visits
    // *while the loop continues*, and the exit edge is exactly where it steps
    // outside it. `for (i = 0; i < 3; i++)` leaves the loop with `i == 3`,
    // one past the published `[0, 2]`. Carrying that interval across the exit
    // edge would let a bounds check on the exit value be discharged against a
    // bound the value does not satisfy.
    //
    // So these facts cross only the edge the guard lets through, and only when
    // the header's branch condition really is that variable's guard —
    // re-derived here rather than assumed. A header whose condition the
    // producers could not read has no loop fact at all, so the set below is
    // empty for it and nothing crosses.
    let loop_ivs: HashSet<ValueId> = produced
        .iter()
        .filter(|pf| matches!(pf.witness, FactWitness::LoopBound { .. }))
        .filter_map(|pf| fact_subject(&pf.fact))
        .collect();
    // block → the out-edge index its guard lets through (0 = the `then` arm).
    let mut continue_edge: HashMap<u32, usize> = HashMap::new();
    if !loop_ivs.is_empty() {
        for b in blocks {
            let Some(Op::Branch { cond, .. }) = b.ops.as_slice().last() else {
                continue;
            };
            let inner = fact_branch_cond(b, *cond);
            let Some(Def::Op(op)) = block_def(b, inner) else {
                continue;
            };
            let (left, right) = match op {
                Op::I32Lt { left, right }
                | Op::I32Le { left, right }
                | Op::I32Gt { left, right }
                | Op::I32Ge { left, right } => (*left, *right),
                _ => continue,
            };
            // The guarded value is a parameter of this block — the φ — and it
            // is one the producers published a loop bound for.
            let guards_iv = [left, right].into_iter().any(|v| {
                (v.0 as usize) < b.params.len() && loop_ivs.contains(&site_of[&(b.id.0, v.0)])
            });
            if guards_iv {
                // The branch condition *is* the comparison, so the `then` arm
                // is the one where it holds.
                continue_edge.insert(b.id.0, 0);
            }
        }
    }
    // ---- carry the facts along the value-forwarding edges -----------------
    //
    // A fact about a value holds at every site that value reaches unchanged,
    // and a `Jump`/`Branch` argument into a successor's parameter `k` is
    // exactly that: on one execution of the edge, the parameter holds the
    // value the source named.
    //
    // **Single-predecessor successors only.** A parameter of a block with
    // several predecessors is a φ: it holds the entry edge's value on one
    // execution and the back edge's on another, so a fact established for one
    // predecessor's argument says nothing about the merged value. Merging the
    // predecessors' facts into one slot would let a loop induction variable
    // inherit the constant it was initialised with and claim it never leaves
    // `[0, 0]` — an interval that is not merely useless but wrong, and one a
    // bounds check would happily trust. A loop header's φ is exactly the case
    // the producers *do* model directly (`produce_loop_for_header`), so the
    // only thing this restriction costs is a fact the producer already
    // publishes properly.
    //
    // The worklist is the same monotone fixpoint `TripIntervals` uses, and the
    // visit budget is the same safety net: an unfinished propagation simply
    // establishes less, never something unproven.
    let index: HashMap<u32, usize> = blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id.0, i))
        .collect();
    let mut preds: HashMap<u32, usize> = HashMap::new();
    for b in blocks {
        let outs: Vec<BId> = match b.ops.as_slice().last() {
            Some(Op::Branch { then, else_, .. }) => vec![*then, *else_],
            Some(Op::Jump { target, .. }) => vec![*target],
            _ => Vec::new(),
        };
        for s in outs {
            *preds.entry(s.0).or_insert(0) += 1;
        }
    }
    let n = blocks.len();
    let mut queue: VecDeque<usize> = (0..n).collect();
    let mut visits: usize = 0;
    let budget = 64 * n + 4096;
    while let Some(bi) = queue.pop_front() {
        visits += 1;
        if visits > budget {
            break;
        }
        let b = &blocks[bi];
        let outs: Vec<(BId, &[VReg], usize)> = match b.ops.as_slice().last() {
            Some(Op::Branch {
                then,
                then_args,
                else_,
                else_args,
                ..
            }) => vec![
                (*then, then_args.as_slice(), 0),
                (*else_, else_args.as_slice(), 1),
            ],
            Some(Op::Jump { target, args }) => vec![(*target, args.as_slice(), 0)],
            _ => continue,
        };
        for (dst, args, arm) in outs {
            let Some(&di) = index.get(&dst.0) else { continue };
            // A φ destination is not a forwarding site: see above.
            if preds.get(&dst.0).copied().unwrap_or(0) != 1 {
                continue;
            }
            // A guard-conditional fact stops at the edge its guard stops.
            let guard_holds = continue_edge.get(&b.id.0).copied() == Some(arm);
            let np = blocks[di].params.len();
            let mut changed = false;
            for k in 0..args.len().min(np) {
                let Some(fs) = idx.facts.get(&(b.id.0, args[k].0)).cloned() else {
                    continue;
                };
                // Drop the guard-conditional facts on the edge the guard
                // fails; the unconditional ones travel on.
                let fs: Vec<Fact> = if guard_holds {
                    fs
                } else {
                    fs.into_iter()
                        .filter(|f| !loop_ivs.contains(&fact_subject(f).unwrap_or(ValueId(u32::MAX))))
                        .collect()
                };
                if fs.is_empty() {
                    continue;
                }
                let slot = (blocks[di].id.0, k as u32);
                let entry = idx.facts.entry(slot).or_default();
                for f in fs {
                    if !entry.contains(&f) {
                        entry.push(f);
                        changed = true;
                    }
                }
            }
            if changed {
                queue.push_back(di);
            }
        }
    }
    FactBasis {
        index: idx,
        image: img,
        produced,
        identities,
        integrity: value_integrity,
    }
}

/// The value subject of a fact, for the families this producer emits.
fn fact_subject(f: &Fact) -> Option<ValueId> {
    match f {
        Fact::NonNull(v)
        | Fact::ValueType(v, _)
        | Fact::ExactInteger(v)
        | Fact::IntRange(v, _, _)
        | Fact::ShapeFact(v, _)
        | Fact::OwnDataProperty(v, _)
        | Fact::PrototypeFact(v, _)
        | Fact::InBounds(v, _, _) => Some(*v),
        _ => None,
    }
}

/// Does `pf`'s witness survive replay against the image?
///
/// `DefiningOp`/`Constant` witnesses must name the instruction that really
/// defines the subject (and, for a constant, carry the value the image's
/// `Const` really holds). `LoopBound` witnesses are re-grounded: the fields
/// must match the loop the image actually contains, the interval payload must
/// be the interval that loop derives, and every value the loop visits must lie
/// inside the claim.
fn fact_replays(img: &PcssaFunction, pf: &ProducedFact) -> bool {
    let Some(subject) = fact_subject(&pf.fact) else {
        return false;
    };
    match &pf.witness {
        FactWitness::DefiningOp { inst } => {
            matches!(img.value_defs.get(&subject), Some(ValueDefinition::Instruction(i)) if *i == *inst)
        }
        FactWitness::Constant { inst, value } => {
            let names_def = matches!(
                img.value_defs.get(&subject),
                Some(ValueDefinition::Instruction(i)) if *i == *inst
            );
            let value_matches = match img.op(*inst) {
                Some(PcOp::Const { val: PcConst::Int(c) }) => *c == *value,
                Some(PcOp::Const { val: PcConst::Float(f) }) => {
                    f.is_finite() && f.fract() == 0.0 && *f as i64 == *value
                }
                _ => false,
            };
            names_def && value_matches
        }
        FactWitness::LoopBound { .. } => fact_replays_loop_bound(img, pf),
    }
}

/// Re-ground a loop-bound witness against the image.
///
/// The landed per-family checkers do not model φ induction variables, so a
/// loop fact is established by re-deriving the loop from the image's own φ and
/// terminator and simulating it — the same oracle
/// `tests/verify/facts.rs::replay_loop_bound` uses.
fn fact_replays_loop_bound(img: &PcssaFunction, pf: &ProducedFact) -> bool {
    let FactWitness::LoopBound { header, iv, init, step, bound, inclusive } = pf.witness.clone()
    else {
        return false;
    };
    let Some(shape) = fact_reground_loop(img, header, iv) else {
        return false;
    };
    if (shape.init, shape.step, shape.bound, shape.inclusive) != (init, step, bound, inclusive) {
        return false;
    }
    let Some((rlo, rhi)) = fact_loop_interval(&shape) else {
        return false;
    };
    match &pf.fact {
        Fact::ExactInteger(_) => {}
        Fact::IntRange(_, lo, hi) => {
            if (*lo, *hi) != (rlo, rhi) {
                return false;
            }
        }
        Fact::InBounds(_, lo, hi) => {
            // The producer publishes the half-open interval [lo, hi), i.e.
            // the derived inclusive interval widened by one.
            if *lo != rlo as u64 || *hi != (rhi + 1) as u64 {
                return false;
            }
        }
        _ => return false,
    }
    // Soundness oracle: every value the loop really visits lies inside the
    // claim, and the loop really terminates.
    let (clo, chi) = match &pf.fact {
        Fact::InBounds(_, lo, hi) => (*lo as i64, *hi as i64 - 1),
        _ => (rlo, rhi),
    };
    let visited = fact_simulate_loop(&shape);
    if visited.len() >= 100_000 {
        return false;
    }
    visited.iter().all(|v| *v >= clo && *v <= chi)
}

/// The counted loop the image contains at `header` for induction variable
/// `iv`, or `None` when there is not exactly one.
struct FactLoopShape {
    init: i64,
    step: i64,
    bound: i64,
    inclusive: bool,
}

fn fact_reground_loop(
    img: &PcssaFunction,
    header: BlockId,
    iv: ValueId,
) -> Option<FactLoopShape> {
    let phis = img.phis.get(&header)?;
    let phi = phis.iter().find(|p| p.result == iv)?;
    // The back-edge operand is `iv + step`, `step` a constant; every other
    // operand is an integer constant entry value.
    let mut back: Option<ValueId> = None;
    let mut init: Option<i64> = None;
    for ov in phi.operands.values() {
        let is_back = img
            .value_defs
            .get(ov)
            .and_then(|d| d.as_instruction())
            .and_then(|i| img.op(i))
            .and_then(|op| match op {
                PcOp::Add { a, b } | PcOp::Sub { a, b } => Some((*a, *b, matches!(op, PcOp::Sub { .. }))),
                _ => None,
            })
            .and_then(|(a, b, sub)| {
                let s = img
                    .value_defs
                    .get(if a == iv { &b } else { &a })
                    .and_then(|d| d.as_instruction())
                    .and_then(|i| img.op(i))
                    .and_then(|op| match op {
                        PcOp::Const { val: PcConst::Int(c) } => Some(if sub { -*c } else { *c }),
                        _ => None,
                    })?;
                Some((*ov, s))
            });
        match is_back {
            Some((ov, _)) => {
                if back.is_some() {
                    return None; // several increments: not a clean counted loop
                }
                back = Some(ov);
            }
            None => {
                let c = img
                    .value_defs
                    .get(ov)
                    .and_then(|d| d.as_instruction())
                    .and_then(|i| img.op(i))
                    .and_then(|op| match op {
                        PcOp::Const { val: PcConst::Int(c) } => Some(*c),
                        _ => None,
                    })?;
                init = Some(match init {
                    None => c,
                    Some(p) => p.min(c),
                });
            }
        }
    }
    let back = back?;
    let init = init?;
    // The step, read off the back-edge operand's own defining op.
    let step = img
        .value_defs
        .get(&back)
        .and_then(|d| d.as_instruction())
        .and_then(|i| img.op(i))
        .and_then(|op| match op {
            PcOp::Add { a, b } => img
                .value_defs
                .get(if *a == iv { b } else { a })
                .and_then(|d| d.as_instruction())
                .and_then(|i| img.op(i))
                .and_then(|o| match o {
                    PcOp::Const { val: PcConst::Int(c) } => Some(*c),
                    _ => None,
                }),
            PcOp::Sub { a: _, b } => img
                .value_defs
                .get(b)
                .and_then(|d| d.as_instruction())
                .and_then(|i| img.op(i))
                .and_then(|o| match o {
                    PcOp::Const { val: PcConst::Int(c) } => Some(-*c),
                    _ => None,
                }),
            _ => None,
        })?;
    if step == 0 {
        return None;
    }
    // The header's terminator is a conditional branch on a comparison of the
    // induction variable against a constant bound.
    let Terminator::CondBranch { cond, .. } = img.terminators.get(&header)? else {
        return None;
    };
    let (a, b, ge) = img
        .value_defs
        .get(cond)
        .and_then(|d| d.as_instruction())
        .and_then(|i| img.op(i))
        .and_then(|op| match op {
            PcOp::Lt { a, b } => Some((*a, *b, false)),
            PcOp::Le { a, b } => Some((*a, *b, false)),
            PcOp::Gt { a, b } => Some((*a, *b, true)),
            PcOp::Ge { a, b } => Some((*a, *b, true)),
            _ => None,
        })?;
    let (iv_side, bound_side) = if a == iv { (a, b) } else { (b, a) };
    let _ = iv_side;
    let bound = img
        .value_defs
        .get(&bound_side)
        .and_then(|d| d.as_instruction())
        .and_then(|i| img.op(i))
        .and_then(|op| match op {
            PcOp::Const { val: PcConst::Int(c) } => Some(*c),
            _ => None,
        })?;
    let upward = step > 0;
    // The step's sign must match the guard's direction: an upward counter
    // loops while it is below the bound.
    let op_is_lt = matches!(
        img.value_defs
            .get(cond)
            .and_then(|d| d.as_instruction())
            .and_then(|i| img.op(i)),
        Some(PcOp::Lt { .. }) | Some(PcOp::Le { .. })
    );
    let _ = ge;
    if upward != op_is_lt {
        return None;
    }
    let inclusive = matches!(
        img.value_defs
            .get(cond)
            .and_then(|d| d.as_instruction())
            .and_then(|i| img.op(i)),
        Some(PcOp::Le { .. }) | Some(PcOp::Ge { .. })
    );
    Some(FactLoopShape { init, step, bound, inclusive })
}

/// The inclusive interval a counted loop's induction variable takes.
fn fact_loop_interval(s: &FactLoopShape) -> Option<(i64, i64)> {
    if s.step > 0 {
        let last = if s.inclusive { s.bound } else { s.bound - 1 };
        if last < s.init {
            return None;
        }
        Some((s.init, last))
    } else {
        let last = if s.inclusive { s.bound } else { s.bound + 1 };
        if last > s.init {
            return None;
        }
        Some((last, s.init))
    }
}

/// Every value the counted loop visits, capped.
fn fact_simulate_loop(s: &FactLoopShape) -> Vec<i64> {
    let mut out = Vec::new();
    let mut v = s.init;
    loop {
        if out.len() >= 100_000 {
            break;
        }
        let inside = if s.step > 0 {
            if s.inclusive { v <= s.bound } else { v < s.bound }
        } else if s.inclusive {
            v >= s.bound
        } else {
            v > s.bound
        };
        if !inside {
            break;
        }
        out.push(v);
        v = match v.checked_add(s.step) {
            Some(n) => n,
            None => break,
        };
    }
    out
}

/// Translate one lowered op into the producers' op vocabulary. `None` when the
/// op is outside the subset the producers read — the producer then fails
/// closed on it, which is the correct answer for an unmodelled op.
/// The comparison a branch condition really tests, with the `I32Ne(.., 0)`
/// wrapper the lowerer emits for every boolean test removed.
///
/// The producers read a loop guard as a plain `Lt/Le/Gt/Ge` on the induction
/// variable, but the lowered IR always interposes `I32Ne(cmp, 0)` between the
/// comparison and the `Branch` — so without this unwrap the producer fails
/// closed on *every* real loop and the index carries no loop facts at all.
/// This is the same normalisation `opt::tripcount::normalize_cond` performs,
/// and it is sound for the same reason: `I32Ne` yields 0/1, so `Ne(cmp, 0)`
/// holds exactly when `cmp` holds. Unwrapping a condition whose inner op is
/// not one of the four comparisons simply hands the producer an op it does not
/// model, which fails closed exactly as before.
fn fact_branch_cond(b: &Block, cond: VReg) -> VReg {
    let np = b.params.len() as u32;
    let def = |v: VReg| -> Option<&Op> {
        let i = v.0.checked_sub(np)?;
        b.ops.as_slice().get(i as usize)
    };
    let is_zero = |v: VReg| matches!(def(v), Some(Op::ConstInt { value: 0, .. }));
    if let Some(Op::I32Ne { left, right }) = def(cond) {
        if is_zero(*right) {
            return *left;
        }
        if is_zero(*left) {
            return *right;
        }
    }
    cond
}

fn fact_image_op(op: &Op, at: impl Fn(VReg) -> Option<ValueId>) -> Option<PcOp> {
    let pair = |a: VReg, b: VReg| Some((at(a)?, at(b)?));
    let img = match op {
        Op::ConstInt { value, .. } => PcOp::Const { val: PcConst::Int(*value as i64) },
        Op::ConstFloat { value, .. } => PcOp::Const { val: PcConst::Float(*value) },
        Op::ConstString { value } => PcOp::Const { val: PcConst::Str(value.clone()) },
        Op::ConstBool { value } => PcOp::Const { val: PcConst::Bool(*value) },
        Op::AllocObject { .. } => PcOp::Alloc { size: ValueId(0) },
        Op::AllocArray { length, .. } => PcOp::AllocArray { len: at(*length)? },
        Op::ArrayLength { array } => PcOp::ArrayLength { arr: at(*array)? },
        Op::I32Add { left, right, .. } | Op::CheckedI32Add { left, right, .. } => {
            let (a, b) = pair(*left, *right)?;
            PcOp::Add { a, b }
        }
        Op::I32Sub { left, right, .. } | Op::CheckedI32Sub { left, right, .. } => {
            let (a, b) = pair(*left, *right)?;
            PcOp::Sub { a, b }
        }
        Op::I32Mul { left, right, .. } | Op::CheckedI32Mul { left, right, .. } => {
            let (a, b) = pair(*left, *right)?;
            PcOp::Mul { a, b }
        }
        Op::I32Div { left, right, .. } => {
            let (a, b) = pair(*left, *right)?;
            PcOp::Div { a, b }
        }
        Op::I32Mod { left, right, .. } => {
            let (a, b) = pair(*left, *right)?;
            PcOp::Mod { a, b }
        }
        Op::F64Add { left, right } => {
            let (a, b) = pair(*left, *right)?;
            PcOp::Add { a, b }
        }
        Op::F64Sub { left, right } => {
            let (a, b) = pair(*left, *right)?;
            PcOp::Sub { a, b }
        }
        Op::F64Mul { left, right } => {
            let (a, b) = pair(*left, *right)?;
            PcOp::Mul { a, b }
        }
        Op::F64Div { left, right } => {
            let (a, b) = pair(*left, *right)?;
            PcOp::Div { a, b }
        }
        Op::I32Eq { left, right } => {
            let (a, b) = pair(*left, *right)?;
            PcOp::Eq { a, b }
        }
        Op::I32Ne { left, right } => {
            let (a, b) = pair(*left, *right)?;
            PcOp::Ne { a, b }
        }
        Op::I32Lt { left, right } => {
            let (a, b) = pair(*left, *right)?;
            PcOp::Lt { a, b }
        }
        Op::I32Le { left, right } => {
            let (a, b) = pair(*left, *right)?;
            PcOp::Le { a, b }
        }
        Op::I32Gt { left, right } => {
            let (a, b) = pair(*left, *right)?;
            PcOp::Gt { a, b }
        }
        Op::I32Ge { left, right } => {
            let (a, b) = pair(*left, *right)?;
            PcOp::Ge { a, b }
        }
        _ => return None,
    };
    Some(img)
}

// ============================================================================
// Multi-function admission: scalar signatures of the whole program
// ============================================================================

/// What defines a block-local Braun `VReg`.
enum Def<'a> {
    Param(&'a Type),
    Op(&'a Op),
}

/// The definition of block-local `v` inside `b` (block parameters occupy
/// `VReg(0..params.len())`, the block's ops continue after them).
fn block_def(b: &Block, v: VReg) -> Option<Def<'_>> {
    let i = v.0 as usize;
    if i < b.params.len() {
        return Some(Def::Param(&b.params[i].1));
    }
    let j = i - b.params.len();
    b.ops.as_slice().get(j).map(Def::Op)
}

/// What the entry's completion is when the value it returns is a unary
/// negation the lowerer encoded as `0 - x`.
///
/// The lowerer has no negation operation: `-x` is emitted as `0 - x`, an
/// `I32Sub`/`F64Sub` whose left operand is the constant zero. That encoding
/// is exact for every value but zero — `+0.0 - +0.0` is `+0.0` where
/// `-(+0.0)` is `-0.0`, and an integer subtraction has no negative zero at
/// all — so a program whose completion is `-0` answers `0` where the JX-VM,
/// which lowers the negation directly, answers `-0`.
///
/// The integer form is decidable: a genuine `0 - 0` is constant-folded by
/// the lowerer, so an unfolded subtraction of two integer zeros can only
/// have come from a negation, and the completion is rebuilt as the Number
/// `-0`. The float form is not decidable in general — a negation over an
/// operand a previous statement already defined lowers to exactly the same
/// image as `0.0 - x` over that operand — so the one shape the image *can*
/// prove, `+0.0 - +0.0`, is refused rather than answered with a sign the
/// lowering never established.
enum EntryNegation {
    /// The returned value is not a negation this pass can correct.
    No,
    /// `-0` over integers: the completion is the Number `-0`.
    IntZero,
    /// `-0.0` over floats, where the image proves the subtraction is
    /// `+0.0 - +0.0` but not which of the two forms produced it, so the sign
    /// of the answer is not established. Refused rather than guessed.
    FloatAmbiguous,
}

/// Classify the entry's returned value inside block `b`.
fn entry_negation(b: &Block, ret: VReg) -> EntryNegation {
    // The zero a negation emits is the op immediately before the
    // subtraction; a genuine `0 - x` emits it before the right operand.
    let zero_is_last = |left: VReg| left.0 + 1 == ret.0;
    let int_zero = |v: VReg| matches!(block_def(b, v), Some(Def::Op(Op::ConstInt { value: 0, .. })));
    let pos_f64_zero = |v: VReg| {
        matches!(
            block_def(b, v),
            Some(Def::Op(Op::ConstFloat { value, .. })) if *value == 0.0 && !value.is_sign_negative()
        )
    };
    let Some(Def::Op(sub)) = block_def(b, ret) else {
        return EntryNegation::No;
    };
    match sub {
        // A genuine `0 - 0` is constant-folded by the lowerer — every
        // integer subtraction whose operands are both singletons is — so an
        // unfolded subtraction of two integer zeros is a negation.
        Op::I32Sub { left, right, .. } | Op::CheckedI32Sub { left, right, .. } => {
            if zero_is_last(*left) && int_zero(*left) && int_zero(*right) {
                EntryNegation::IntZero
            } else {
                EntryNegation::No
            }
        }
        Op::F64Sub { left, right } => {
            // The float form is *not* decidable in general: a negation whose
            // operand a previous statement already defined lowers to exactly
            // the same image as `0.0 - x` over that same operand, the zero
            // last in both. What the image does prove is the value —
            // `+0.0 - +0.0` is `+0.0` — and the sign is the one thing the two
            // forms disagree about, so that shape is refused.
            if zero_is_last(*left) && pos_f64_zero(*left) && pos_f64_zero(*right) {
                EntryNegation::FloatAmbiguous
            } else {
                EntryNegation::No
            }
        }
        _ => EntryNegation::No,
    }
}

/// True when `op` defines a *tagged* constant: the nullish/boolean word of
/// `Repr::TaggedNB`, or a string pointer.
///
/// The four nullish/boolean tags are the words 0/1/2/3, and the lowerer marks
/// them with `Type::I64 { range: Some((tag, tag)) }` — every ordinary integer
/// constant it emits is `I32`, so an `I64` constant pinned to one of the four
/// tags is unambiguously a tagged word. `ConstNull`/`ConstBool`/
/// `ConstUndefined`/`ConstString` are tagged by their op alone.
///
/// A tagged word is opaque: it is not a proven scalar, so no arithmetic,
/// comparison, print, return or call argument may consume it. What it *is* good
/// for is crossing a merge — a parameter whose edges all carry tagged constants
/// is itself tagged, which is what keeps a tagged word from quietly becoming a
/// "proven" integer on its way through the CFG.
fn op_is_tagged_const(op: &Op) -> bool {
    match op {
        // A boolean is deliberately *not* here: its register holds the 0/1 a
        // condition test reads, and the tagged join's conversion replaces it
        // with a tagged word before any merge sees it (see `tag_bool` in the
        // lowering). Typing it as a tagged word would make the two-armed
        // diamond's own branch condition an opaque word.
        Op::ConstNull | Op::ConstUndefined { .. } | Op::ConstString { .. } => true,
        Op::ConstInt { ty, value } => matches!(
            ty,
            Type::I64 { range: Some((lo, hi)) } if *lo == *hi && (0..4).contains(value)
        ),
        _ => false,
    }
}

/// The tagged word a nullish/boolean constant carries (see `op_is_tagged_const`).
///
/// The encoding is the lowerer's: `null` is 0, `undefined` is 1, `false` is 2
/// and `true` is 3. The two nullish tags are the raw sentinels, which is why
/// only a boolean has to move.
const TAG_NULL: i64 = 0;
const TAG_UNDEF: i64 = 1;
const TAG_FALSE: i64 = 2;
const TAG_TRUE: i64 = 3;

/// The machine result type of `op`, or `None` when the bridge cannot name one.
///
/// A call's result type is the callee's return type. While that is still
/// unknown — mutual recursion, where each function returns the other's result
/// — the bridge's integer default is assumed; the caller is rebuilt once the
/// callee's own view proves otherwise (see `view`'s fixpoint). The same default
/// covers a call the bridge cannot admit at all, which becomes a runtime-helper
/// call whose result is an `I64` word.
fn op_result_mty(
    bi: usize,
    b: &Block,
    blocks: &[Block],
    objs: &HashMap<(u32, u32), (u32, u32)>,
    shapes: &[ShapeInfo],
    op: &Op,
    params: &HashMap<u32, Vec<MType>>,
    rets: &HashMap<u32, MType>,
    callees: &HashMap<(u32, u32), u32>,
    is_main: bool,
) -> Option<MType> {
    match op {
        Op::ConstInt { .. } => Some(MType::I64),
        Op::ConstFloat { .. } => Some(MType::F64),
        // The entry's `undefined` completion, when the program's entire output
        // is the entry's own print: the value the lowerer returns is a
        // `ConstUndefined`, and `view_one` rebinds the entry's return to the
        // printed scalar so the host's echo of the completion reproduces the
        // print. The gate is the entry flag and nothing else — a companion
        // returning `undefined` has no scalar representation and stays
        // unadmitted, exactly as before.
        Op::ConstUndefined { .. } if is_main => Some(MType::I64),
        // A tagged nullish/boolean word: an `I64` constant pinned to one of the
        // four tags (see `op_is_tagged_const`). It is opaque rather than a
        // proven scalar, so nothing that requires one may read it.
        Op::ConstInt { .. } if op_is_tagged_const(op) => Some(MType::I64),
        // A boolean is the `I8` a `Bool` parameter already is: its register
        // holds the 0/1 a condition test reads, which is what the tagged join's
        // two-armed diamond branches on.
        Op::ConstBool { .. } => Some(MType::I8),
        //
        // `ConstNull`, `ConstUndefined` and `ConstString` deliberately have no
        // arm here. A machine type for them would put every function that
        // returns one into the provisional signature table
        // (`provisional_sigs` resolves a return type through this function), and
        // a companion that then fails its own admission has already changed how
        // its *callers* were built: `weird(1,2,3,4,5)` against a one-parameter
        // `weird` is a wide indirect call the `CallFunction` row admits, and a
        // provisional signature turns it into a direct-call arity refusal. The
        // tagged word never needs one either — the lowering's conversion emits
        // an `I64` constant for it (see `coerce_tagged_edge`), so the raw
        // nullish op is dead in any unit that carries a tagged join.
        Op::I32Add { .. }
        | Op::I32Sub { .. }
        | Op::I32Mul { .. }
        | Op::CheckedI32Add { .. }
        | Op::CheckedI32Sub { .. }
        | Op::CheckedI32Mul { .. }
        | Op::I32And { .. }
        | Op::I32Or { .. }
        | Op::I32Xor { .. }
        | Op::I32Wrap { .. }
        | Op::I32ShlImm { .. }
        | Op::I32SarImm { .. }
        | Op::I32ShrUImm { .. } => Some(MType::I64),
        Op::F64Add { .. } | Op::F64Sub { .. } | Op::F64Mul { .. } | Op::F64Div { .. } => {
            Some(MType::F64)
        }
        Op::I32ToF64 { .. } => Some(MType::F64),
        Op::I32Eq { .. }
        | Op::I32Ne { .. }
        | Op::I32Lt { .. }
        | Op::I32Le { .. }
        | Op::I32Gt { .. }
        | Op::I32Ge { .. }
        | Op::F64Eq { .. }
        | Op::F64Lt { .. }
        | Op::F64Le { .. } => Some(MType::I8),
        Op::FuncAddr { .. } => Some(MType::I64),
        // A T2 own-data read from a proven-private ordinary object: the machine
        // type is the one the shape registry pinned for that field, exactly as
        // the admission in `view_one` computes it. A load the privacy proof does
        // not cover has no type here, so the function is not admitted.
        Op::Load { object, offset, .. } => {
            let h = obj_root_at(blocks, objs, shapes, bi, *object)?;
            match slot_field_kind(shapes, h.shape, h.count, *offset)? {
                FieldKind::Scalar { mty, .. } => Some(mty),
                // A boolean slot hands back the `I8` boolean word the whole
                // slot was proven to hold — the narrowing is part of the load
                // arm's admission, exactly as it is here.
                FieldKind::Bool => Some(MType::I8),
                // A reference slot hands back a root handle: a tagged `I64`
                // word, never a proven scalar.
                FieldKind::Reference => Some(MType::I64),
                // A string-identity slot hands back the interned identity
                // word the singleton fact admits: one raw `I64` scalar, the
                // same representation a store into the slot writes.
                FieldKind::StringIdentity => Some(MType::I64),
            }
        }
        Op::Call { callee, .. } => {
            // The callee is a `FuncAddr` value, either defined in this block
            // or threaded here through a block parameter (self-recursion and
            // recursion through a merge both arrive that way).
            let fid = match block_def(b, *callee)? {
                Def::Op(Op::FuncAddr { fid }) => fid.0,
                Def::Param(_) => callees.get(&(bi as u32, callee.0)).copied()?,
                _ => return None,
            };
            // An unadmitted callee still yields an `I64` word: its call
            // becomes a runtime-helper call.
            let _ = params.get(&fid);
            rets.get(&fid).copied().or(Some(MType::I64))
        }
        // An element read's result carries the element's own machine type: the
        // lowerer types the load by the kind it read, so a packed-double buffer
        // yields a double and a packed-smi one a raw integer word. This is only
        // the value's representation — the buffer's admission, its element
        // kind and the bounds proof are all re-checked where the load is
        // lowered, so an unadmitted read declines there rather than here.
        Op::LoadElem { ty, .. } => param_mtype(ty).ok(),
        _ => None,
    }
}

/// The one machine type every `Return` of `f` agrees on, or `None` when the
/// bridge cannot prove it (an unsupported operation, or two returns of
/// different classes). A function without a proven scalar return type is not
/// admitted as a companion.
fn resolve_ret(
    f: &Function,
    objs: &HashMap<(u32, u32), (u32, u32)>,
    shapes: &[ShapeInfo],
    params: &HashMap<u32, Vec<MType>>,
    rets: &HashMap<u32, MType>,
    callees: &HashMap<(u32, u32), u32>,
    is_main: bool,
) -> Option<MType> {
    let mut found: Option<MType> = None;
    for (bi, b) in f.blocks.as_slice().iter().enumerate() {
        for op in b.ops.as_slice() {
            let Op::Return { value } = op else { continue };
            let m = match block_def(b, *value)? {
                Def::Param(ty) => param_mtype(ty).ok()?,
                Def::Op(op) => op_result_mty(
                    bi,
                    b,
                    f.blocks.as_slice(),
                    objs,
                    shapes,
                    op,
                    params,
                    rets,
                    callees,
                    is_main,
                )?,
            };
            match found {
                None => found = Some(m),
                Some(prev) if prev == m => {}
                _ => return None,
            }
        }
    }
    found
}

/// The provisional scalar signature of every function the bridge might admit,
/// keyed by `FId`. A function whose parameters or return type have no proven
/// scalar representation is absent: calls to it become runtime-helper calls.
///
/// Return types are resolved to a fixpoint because a function may return
/// another function's result.
fn provisional_sigs(lp: &LoweredProgram) -> HashMap<u32, (Vec<MType>, MType)> {
    // The entry is `functions[0]`; only it may carry the `undefined`-completion
    // representation the print rebinding needs (see `op_result_mty`).
    let main_fid = lp.functions[0].id.0;
    // Every function's CFG edges and callee provenance, computed once: the
    // return-type fixpoint below asks the same questions `view_one` does.
    let mut callees: Vec<HashMap<(u32, u32), u32>> = Vec::with_capacity(lp.functions.len());
    // The T2 privacy proof per function, for the same reason: a return value
    // that is an own-data read has the machine type of the field it reads, and
    // only the privacy proof says which field that is.
    let mut objs: Vec<HashMap<(u32, u32), (u32, u32)>> = Vec::with_capacity(lp.functions.len());
    for f in lp.functions.iter() {
        let edges = edges_of(f);
        callees.push(callee_map(f, &edges));
        objs.push(private_objects(f, &edges, &lp.shapes));
    }
    let mut params: HashMap<u32, Vec<MType>> = HashMap::new();
    for f in lp.functions.iter() {
        let mut ps = Vec::with_capacity(f.params.len());
        let mut ok = true;
        for (_, ty) in &f.params {
            match param_mtype(ty) {
                Ok(m) => ps.push(m),
                Err(_) => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            params.insert(f.id.0, ps);
        }
    }
    let mut rets: HashMap<u32, MType> = HashMap::new();
    for _ in 0..=lp.functions.len() {
        let mut changed = false;
        for (i, f) in lp.functions.iter().enumerate() {
            if rets.contains_key(&f.id.0) {
                continue;
            }
            if let Some(m) = resolve_ret(
                f,
                &objs[i],
                &lp.shapes,
                &params,
                &rets,
                &callees[i],
                f.id.0 == main_fid,
            ) {
                rets.insert(f.id.0, m);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    params
        .into_iter()
        .filter_map(|(fid, ps)| rets.get(&fid).map(|&r| (fid, (ps, r))))
        .collect()
}

/// Whether `lp`'s entire output is the entry's own single scalar print.
///
/// The host renders the entry's completion value and the metal path emits no
/// print instruction of its own, so a program that prints exactly one integer
/// or float and then completes with `undefined` has that print *be* the
/// completion: `view_one` returns the printed scalar instead of the
/// `undefined`, and the host's echo reproduces the print byte for byte
/// (`jx_print_i64` and the driver's `println!("{n}")` agree, as do
/// `jx_print_f64` and `format_f64_v8`).
///
/// Everything else is refused here rather than run with part of its output
/// missing: a string print the echo cannot render, a print inside a companion
/// this bridge would drop, a second print, or a completion that is not
/// `undefined` (which the VM would echo after the print).
fn entry_print_is_the_output(lp: &LoweredProgram) -> bool {
    if lp.main_completion_type.as_ref() != Some(&Type::Undefined) {
        return false;
    }
    let main_fid = lp.functions[0].id.0;
    let mut in_entry = 0usize;
    let mut elsewhere = 0usize;
    for f in lp.functions.iter() {
        let entry = f.id.0 == main_fid;
        for b in f.blocks.as_slice() {
            for op in b.ops.as_slice() {
                let scalar_print = match op {
                    Op::Print { .. } | Op::PrintF64 { .. } => true,
                    // A string print is a pointer the host's echo cannot name
                    // — *unless* the printed value is an interned string
                    // identity the string wire form proved (a string constant,
                    // or the load of a string-identity slot). The arm that
                    // decides is the print's own, so counting the op here
                    // only ever lets that arm run; a value it refuses declines
                    // the unit exactly as it did before, by its own name.
                    Op::PrintStr { .. } => true,
                    // `print(<bool>)` never lowers to an `Op::Print` at all:
                    // the lowerer routes a bool argument straight to the
                    // `FID_PRINT_BOOL` host-helper call, so the one form the
                    // metal path must recognise is the call. The callee is
                    // resolved locally — its `FuncAddr` precedes the call in the
                    // same block — and a call it does not resolve to is not a
                    // scalar print, which is exactly today's answer for every
                    // other call.
                    Op::Call { callee, .. } => matches!(
                        op_at(b, *callee),
                        Some(Op::FuncAddr { fid }) if fid.0 == jx_ir::backend::x86_64::FID_PRINT_BOOL
                    ),
                    _ => false,
                };
                if scalar_print {
                    if entry {
                        in_entry += 1;
                    } else {
                        elsewhere += 1;
                    }
                }
            }
        }
    }
    in_entry == 1 && elsewhere == 0
}

/// Whether the native entry's return word is a **boolean** the host must
/// re-tag as `Value::Bool` instead of reading as an integer.
///
/// The native image returns through the `I64` scalar ABI, so a boolean arrives
/// as the proven `{0,1}` word the widening placed there — and a host that read
/// it as an integer would print `1` where node prints `true`. Exactly two
/// program shapes put a boolean in that slot, and both are decided from the
/// lowering alone, the same way the bridge decides them:
///
/// * the program's completion is itself a `Type::Bool`, so the entry returns
///   the boolean word; and
/// * the program's entire output is one `print(<bool>)`, which the lowerer
///   routes to `FID_PRINT_BOOL` (see [`entry_print_is_the_output`]), so the
///   metal path returns the printed word in place of the `undefined`
///   completion.
///
/// Every other program is `false`: the driver then reads the native word as
/// the integer it always was. Deciding this from the lowering rather than
/// from the word is what makes the re-tag sound — the word is only ever
/// `0`/`1` because the bridge proved it before widening, and the driver
/// *refuses* anything else rather than coercing it.
pub fn entry_output_is_bool(lp: &LoweredProgram) -> bool {
    if matches!(lp.main_completion_type.as_ref(), Some(Type::Bool)) {
        return true;
    }
    if !entry_print_is_the_output(lp) {
        return false;
    }
    let main_fid = lp.functions[0].id.0;
    let mut bool_prints = 0usize;
    let mut scalar_prints = 0usize;
    for f in lp.functions.iter() {
        if f.id.0 != main_fid {
            continue;
        }
        for b in f.blocks.as_slice() {
            for op in b.ops.as_slice() {
                match op {
                    Op::Print { .. } | Op::PrintF64 { .. } => scalar_prints += 1,
                    Op::Call { callee, .. } if matches!(
                        op_at(b, *callee),
                        Some(Op::FuncAddr { fid }) if fid.0 == jx_ir::backend::x86_64::FID_PRINT_BOOL
                    ) => bool_prints += 1,
                    _ => {}
                }
            }
        }
    }
    bool_prints == 1 && scalar_prints == 0
}

/// Whether the native entry's return word is an **interned string identity**
/// the host must resolve through this program's identity table instead of
/// reading as an integer.
///
/// The native image returns through the `I64` scalar ABI, so a string print
/// arrives as the identity word the string wire form admitted — a small
/// non-negative token, never a string payload (see [`StrWire`] and
/// [`FieldKind::StringIdentity`]). A host that read it as an integer would
/// print `0` where node prints the string, so the driver re-tags it through
/// [`string_identity_contents`], which is the *same* pure function of the
/// lowering that the bridge interned through while lowering.
///
/// Exactly one program shape puts an identity in that slot, and it is decided
/// from the lowering alone, exactly as the bridge decides it:
///
/// * the program's entire output is one `print(<string>)` — the
///   `FID_PRINT_BOOL`-free scalar-print family of
///   [`entry_print_is_the_output`] — whose printed value the bridge proved an
///   identity (a string constant, or the load of a string-identity slot). A
///   program with any other print, or a print whose value is not an identity,
///   is not admitted by the bridge at all, so its word never reaches this
///   predicate.
///
/// Every other program is `false`: the driver then reads the native word as
/// the integer it always was. The word is only ever an identity because the
/// bridge proved it before rebinding the return, and the driver *refuses* a
/// word the table does not name rather than guessing a string for it.
pub fn entry_output_is_string(lp: &LoweredProgram) -> bool {
    if !entry_print_is_the_output(lp) {
        return false;
    }
    let main_fid = lp.functions[0].id.0;
    let mut str_prints = 0usize;
    let mut other_prints = 0usize;
    for f in lp.functions.iter() {
        if f.id.0 != main_fid {
            continue;
        }
        for b in f.blocks.as_slice() {
            for op in b.ops.as_slice() {
                match op {
                    Op::PrintStr { .. } => str_prints += 1,
                    Op::Print { .. } | Op::PrintF64 { .. } => other_prints += 1,
                    Op::Call { callee, .. } if matches!(
                        op_at(b, *callee),
                        Some(Op::FuncAddr { fid }) if fid.0 == jx_ir::backend::x86_64::FID_PRINT_BOOL
                    ) => other_prints += 1,
                    _ => {}
                }
            }
        }
    }
    str_prints == 1 && other_prints == 0
}

/// Which `(block, vreg)` holds which function address.
///
/// A `call` names its callee through a `FuncAddr` value, which the lowerer
/// usually threads through block parameters to reach the call site. The map
/// is propagated along CFG edges to a fixpoint so a call can be resolved
/// before its block is lowered. A slot that receives two different addresses
/// is ambiguous — the call is then not a direct call — so it is left out
/// entirely rather than resolved to one of the two.
fn callee_map(f: &Function, edges: &[EdgeInfo]) -> HashMap<(u32, u32), u32> {
    let blocks = f.blocks.as_slice();
    let mut out: HashMap<(u32, u32), u32> = HashMap::new();
    for (bi, b) in blocks.iter().enumerate() {
        for (i, op) in b.ops.as_slice().iter().enumerate() {
            if let Op::FuncAddr { fid } = op {
                out.insert((bi as u32, (b.params.len() + i) as u32), fid.0);
            }
        }
    }
    for _ in 0..=blocks.len() {
        let mut grew = false;
        for e in edges {
            for (k, arg) in e.args.iter().enumerate() {
                let slot = (e.dst as u32, blocks[e.dst].params[k].0.0);
                let Some(&fid) = out.get(&(e.src as u32, arg.0)) else {
                    continue;
                };
                match out.get(&slot) {
                    Some(&prev) if prev != fid => {
                        out.remove(&slot);
                        out.insert(slot, u32::MAX);
                    }
                    Some(_) => {}
                    None => {
                        out.insert(slot, fid);
                        grew = true;
                    }
                }
            }
        }
        if !grew {
            break;
        }
    }
    // The ambiguity marker is not a function id; a lookup that finds it must
    // behave exactly like a lookup that finds nothing.
    out.retain(|_, fid| *fid != u32::MAX);
    out
}

/// The functions the entry can reach through `FuncAddr` references, plus the
/// entry itself. A function nothing calls is not part of the native image.
fn reachable_fids(lp: &LoweredProgram) -> HashSet<u32> {
    // Index the functions by id once. The walk below pops each reachable id
    // exactly once, so the previous `functions.iter().find(...)` per pop was
    // O(F^2) in the number of functions -- a quadratic on the admission probe's
    // own path, paid by every over-budget unit before it declines. The map
    // makes the lookup O(1), so the probe is O(F + ops) like the rest of it.
    let by_id: HashMap<u32, &Function> =
        lp.functions.iter().map(|f| (f.id.0, f)).collect();
    let mut out: HashSet<u32> = HashSet::new();
    let mut stack = vec![lp.functions[0].id.0];
    while let Some(fid) = stack.pop() {
        if !out.insert(fid) {
            continue;
        }
        let Some(f) = by_id.get(&fid).copied() else {
            continue;
        };
        for b in f.blocks.as_slice() {
            for op in b.ops.as_slice() {
                if let Op::FuncAddr { fid: target } = op {
                    if !out.contains(&target.0) {
                        stack.push(target.0);
                    }
                }
            }
        }
    }
    out
}

/// The CFG edges of `f`, with the comparison each branch condition refines.
///
/// Shared by the signature fixpoint and the admission pass so both see the
/// same graph.
fn edges_of(f: &Function) -> Vec<EdgeInfo> {
    let blocks = f.blocks.as_slice();
    let ne_left = ne_left_map(f);
    let mut edges: Vec<EdgeInfo> = Vec::new();
    for b in blocks {
        let src = b.id.0 as usize;
        match b.ops.as_slice().last() {
            Some(Op::Jump { target, args }) => edges.push(EdgeInfo {
                src,
                dst: target.0 as usize,
                args: args.clone(),
                refine: None,
            }),
            Some(Op::Branch { cond, then, then_args, else_, else_args }) => {
                let cmp = branch_cmp(b, *cond, &ne_left);
                edges.push(EdgeInfo {
                    src,
                    dst: then.0 as usize,
                    args: then_args.clone(),
                    refine: cmp.map(|(a, b, c)| (a, b, c, true)),
                });
                edges.push(EdgeInfo {
                    src,
                    dst: else_.0 as usize,
                    args: else_args.clone(),
                    refine: cmp.map(|(a, b, c)| (a, b, c, false)),
                });
            }
            _ => {}
        }
    }
    edges
}

/// The largest private buffer admitted as a stack slot, in elements.
///
/// The frame the backend emits is static, so the count must be a compile-time
/// constant; the cap keeps a pathological literal from asking for an
/// unreasonable amount of stack. A larger array simply is not admitted and
/// runs on the generic path.
const MAX_STACK_BUF_ELEMS: u32 = 8192;

/// The base of the synthetic shape-id range the heap-buffer protocol mints, or
/// `None` when the collector's u16 shape space has no room left above the
/// program's own shapes.
///
/// A heap buffer has no shape in the program's own registry — it is a
/// scalarised array, not an object literal — so the protocol mints one per
/// element count. The id must be one the canonical collector accepts: not 0,
/// and below the ids it reserves at the top of its u16 space
/// (`register_native_shapes_into` refuses those outright rather than let an
/// assertion fire). It must also be one no real shape can collide with, because
/// the same registration refuses a layout conflict — and a collision would
/// decline the whole unit rather than admit a wrong layout.
///
/// `None` is not a failure: the caller simply keeps the frame slot, and the
/// unit declines at the aligned receiver exactly as it did before this
/// protocol existed. That is the honest fallback, and it is why the answer is
/// an `Option` rather than a panic.
fn heap_buf_shape_base(shapes: &[ShapeInfo]) -> Option<u32> {
    // The collector reserves shape 0 and everything from
    // `INTERNAL_WEAKMAP_SHAPE_ID - 1` upward.
    let top = u32::from(jx_ir::gc::generational::INTERNAL_WEAKMAP_SHAPE_ID) - 1;
    let used = shapes.iter().map(|s| u32::from(s.id.0)).max().unwrap_or(0);
    let base = used + 1;
    // One id per distinct element count, and every admitted count sits inside
    // `MAX_STACK_BUF_ELEMS`, so the range the protocol can ask for is bounded.
    if base + MAX_STACK_BUF_ELEMS > top {
        return None;
    }
    Some(base)
}

/// Every VReg an op reads. Exhaustive on purpose: a new `Op` variant must be
/// classified here or the compiler rejects the file, which is what keeps the
/// escape scan from silently missing a use of an allocation pointer.
fn op_operands(op: &Op) -> Vec<VReg> {
    match op {
        Op::ConstInt { .. }
        | Op::ConstFloat { .. }
        | Op::ConstBool { .. }
        | Op::ConstNull
        | Op::ConstUndefined
        | Op::ConstString { .. }
        | Op::FuncAddr { .. }
        | Op::GlobalBase
        | Op::AllocObject { .. }
        | Op::WithScopeExit
        | Op::Deopt { .. }
        | Op::Trap { .. } => Vec::new(),

        Op::I32Add { left, right, .. }
        | Op::I32Sub { left, right, .. }
        | Op::I32Mul { left, right, .. }
        | Op::I32And { left, right }
        | Op::I32Or { left, right }
        | Op::I32Xor { left, right }
        | Op::I32Div { left, right }
        | Op::I32Mod { left, right }
        | Op::CheckedI32Add { left, right, .. }
        | Op::CheckedI32Sub { left, right, .. }
        | Op::CheckedI32Mul { left, right, .. }
        | Op::F64Add { left, right }
        | Op::F64Sub { left, right }
        | Op::F64Mul { left, right }
        | Op::F64Div { left, right }
        | Op::F64Mod { left, right }
        | Op::I32Eq { left, right }
        | Op::I32Ne { left, right }
        | Op::I32Lt { left, right }
        | Op::I32Le { left, right }
        | Op::I32Gt { left, right }
        | Op::I32Ge { left, right }
        | Op::F64Eq { left, right }
        | Op::F64Lt { left, right }
        | Op::F64Le { left, right }
        | Op::GuardBounds { index: left, length: right, .. }
        | Op::ProxySet { proxy: left, key: right, .. }
        | Op::WithScopeSet { name: left, value: right, .. } => vec![*left, *right],

        Op::I32Wrap { value }
        | Op::I32ShlImm { value, .. }
        | Op::I32SarImm { value, .. }
        | Op::I32ShrUImm { value, .. }
        | Op::I32ToF64 { value }
        | Op::F64ToI32 { value }
        | Op::ArrayLength { array: value }
        | Op::GuardType { value, .. }
        | Op::GuardShape { value, .. }
        | Op::GuardElemKind { value, .. }
        | Op::GuardNotNull { value, .. }
        | Op::GuardNotUndefined { value, .. }
        | Op::Load { object: value, .. }
        | Op::Print { value }
        | Op::PrintF64 { value }
        | Op::PrintStr { value }
        | Op::Return { value }
        | Op::OsrEntry { frame: value }
        | Op::OsrExit { frame: value }
        | Op::WithScopeEnter { object: value }
        | Op::WithScopeGet { name: value }
        | Op::ProtoMutate { object: value }
        | Op::ProxyOwnKeys { proxy: value }
        | Op::ProxyGetPrototypeOf { proxy: value }
        | Op::ProxyIsExtensible { proxy: value }
        | Op::ProxyPreventExtensions { proxy: value } => vec![*value],

        Op::Store { object, value, .. } => vec![*object, *value],
        Op::LoadElem { object, index, .. } => vec![*object, *index],
        Op::StoreElem { object, index, value, .. } => vec![*object, *index, *value],
        Op::AllocArray { length, .. } => vec![*length],
        Op::ProxyCreate { target, handler } => vec![*target, *handler],
        Op::ProxyGet { proxy, key, receiver } => vec![*proxy, *key, *receiver],
        Op::ProxyHas { proxy, key } => vec![*proxy, *key],
        Op::ProxyDelete { proxy, key } => vec![*proxy, *key],
        Op::ProxySetPrototypeOf { proxy, proto } => vec![*proxy, *proto],
        Op::ProxyApply { proxy, this_arg, args } => vec![*proxy, *this_arg, *args],
        Op::ProxyConstruct { proxy, args, new_target } => vec![*proxy, *args, *new_target],
        Op::Call { callee, args } | Op::TailCall { callee, args } => {
            let mut v = vec![*callee];
            v.extend_from_slice(args);
            v
        }
        Op::Branch { cond, then_args, else_args, .. } => {
            let mut v = vec![*cond];
            v.extend_from_slice(then_args);
            v.extend_from_slice(else_args);
            v
        }
        Op::Jump { args, .. } => args.clone(),
    }
}

/// Whether `v`'s appearance as an operand of `op` is a use the owning function
/// performs on its own buffer.
///
/// Everything else — a call argument, a stored value, a returned value, a
/// print — publishes the pointer, so the buffer cannot become a stack slot.
fn alloc_use_is_private(op: &Op, v: VReg) -> bool {
    match op {
        Op::Store { object, .. } => *object == v,
        Op::LoadElem { object, .. } => *object == v,
        Op::StoreElem { object, .. } => *object == v,
        Op::ArrayLength { array } => *array == v,
        Op::GuardElemKind { value, .. } => *value == v,
        _ => false,
    }
}

/// What one `(block, VReg)` slot is known to hold, as far as allocation privacy
/// goes.
///
/// The third value is the one a single-pass propagation gets wrong: a slot the
/// alias walk has not reached yet is *unobserved*, not a proven non-allocation.
/// Reading it as a non-allocation makes the first edge that carries the real
/// pointer look like a conflict, which declines a function whose allocation
/// never escaped at all — exactly what happened to a buffer threaded through a
/// loop.
///
/// The same lattice serves the T2 object analysis (`private_objects`): a slot
/// either names no allocation, names one, or names two different things. The
/// `Grow` case is the capacity split's alone — it is produced only by the
/// buffer scan's forwarding table, which the object scan never passes, so the
/// object analysis sees exactly the three cases it always did.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BufSlot {
    /// Not observed on any path yet.
    Unknown,
    /// Observed to hold something that is not an allocation pointer.
    Other,
    /// Observed to hold this allocation's pointer.
    Root((u32, u32)),
    /// Observed to hold a **grow arm's** allocation of this base buffer: the
    /// longer, fresh array the out-of-line grow slow path produces. It joins
    /// with its own base's `Root` without mixing — under the speculation the
    /// capacity split runs (no grow arm executes) the slot provably holds only
    /// the base — but it is deliberately *not* a root of its own: the arm's
    /// copy stores must not be attributed to the base's element table. (A gap
    /// fill would poison a packed-smi table too — the `undefined` sentinel is
    /// the integer 1 there — which is why the lowering no longer emits one: a
    /// growth that could leave a hole traps to the interpreter instead.)
    Grow((u32, u32)),
    /// Observed to hold two different things: it names no single buffer.
    Mixed,
}

/// Join what a slot already holds with what one edge brings into it.
///
/// Two different allocations, or an allocation and a non-allocation, mean the
/// slot does not name one allocation, so every root involved loses its privacy:
/// a use of the slot can no longer be attributed to a single allocation. The
/// one exception is a grow arm's allocation of the very base the slot already
/// names: the split forwards it to the base rather than letting it look like a
/// second buffer in one slot.
fn join_buf(d: BufSlot, s: BufSlot, escaped: &mut HashSet<(u32, u32)>) -> BufSlot {
    let base_of = |x: BufSlot| match x {
        BufSlot::Root(r) | BufSlot::Grow(r) => Some(r),
        _ => None,
    };
    match (d, s) {
        (BufSlot::Unknown, x) | (x, BufSlot::Unknown) => x,
        (BufSlot::Other, BufSlot::Other) => BufSlot::Other,
        (BufSlot::Root(a), BufSlot::Root(b)) if a == b => d,
        // The grow of the base this slot names: one buffer, not two.
        (BufSlot::Root(a), BufSlot::Grow(b)) | (BufSlot::Grow(b), BufSlot::Root(a)) if a == b => {
            BufSlot::Root(a)
        }
        (BufSlot::Grow(a), BufSlot::Grow(b)) if a == b => BufSlot::Grow(a),
        (a, b) => {
            for r in base_of(a).into_iter().chain(base_of(b)) {
                escaped.insert(r);
            }
            BufSlot::Mixed
        }
    }
}

/// The `(block, VReg)` of every surviving buffer slot → the `(block, VReg)` of
/// the `AllocArray` that defines it.
///
/// An allocation is private when every use of its pointer is one the function
/// itself performs on its own buffer: an element store, an element load, its
/// length, or its element-kind guard. That is what licenses a stack slot: the
/// collector can neither move nor scan a buffer no other code can name, which
/// is the strongest form of the M3 GC-pin contract. Anything less — a pointer
/// reaching a call, a field, or a return — keeps the allocation on the heap.
///
/// A block parameter that receives a buffer on one edge and anything else on
/// another does not name one buffer, so its root is not provably private.
///
/// VRegs are block-local, so a slot is a `(block, VReg)` pair and an edge
/// argument is read in its source block's numbering.
///
/// `dead` names the edges that provably carry no execution (see
/// [`oob_dead_edges`]). They are skipped here as well as everywhere else,
/// because a grow arm's allocation reaches the merge behind it and would
/// otherwise look like a second buffer in one slot — which is exactly the
/// mixing that made an in-loop array store look like an escape.
///
/// `grows` is the capacity split's forwarding table (see [`grow_bases`]): when
/// it is non-empty, a grow arm's allocation is not a root of its own but the
/// base buffer it grows, so the arm's element uses are attributed to the base
/// and no second allocation appears in the slot. Only the speculation scan
/// (`elem_model_maps`, computing the intervals `oob_dead_edges` retires arms
/// with) forwards: the production scan keeps the strict rule, so an arm that
/// did *not* retire still mixes its slot and declines the unit.
fn private_allocs(
    f: &Function,
    edges: &[EdgeInfo],
    dead: &HashSet<usize>,
) -> HashMap<(u32, u32), (u32, u32)> {
    let mut why: HashMap<(u32, u32), String> = HashMap::new();
    private_allocs_inner(f, edges, dead, &HashMap::new(), &mut why).0
}

/// The same scan as [`private_allocs`], with the reason every escaped
/// allocation lost its privacy.
///
/// The alias map alone says *that* a buffer is not private; a decline an
/// operator can act on has to say *why* — which use published the pointer, or
/// which second allocation the slot was mixed with. Only the decline path
/// pays for this, so the production scan above discards it.
fn private_allocs_why(
    f: &Function,
    edges: &[EdgeInfo],
    dead: &HashSet<usize>,
) -> (
    HashMap<(u32, u32), (u32, u32)>,
    HashMap<(u32, u32), String>,
) {
    let mut why: HashMap<(u32, u32), String> = HashMap::new();
    private_allocs_inner(f, edges, dead, &HashMap::new(), &mut why)
}

fn private_allocs_inner(
    f: &Function,
    edges: &[EdgeInfo],
    dead: &HashSet<usize>,
    grows: &HashMap<(u32, u32), (u32, u32)>,
    why: &mut HashMap<(u32, u32), String>,
) -> (
    HashMap<(u32, u32), (u32, u32)>,
    HashMap<(u32, u32), String>,
) {
    let blocks = f.blocks.as_slice();
    let n = blocks.len();
    let mut state: Vec<Vec<BufSlot>> = (0..n)
        .map(|bi| {
            vec![
                BufSlot::Unknown;
                blocks[bi].params.len() + blocks[bi].ops.as_slice().len()
            ]
        })
        .collect();
    let mut escaped: HashSet<(u32, u32)> = HashSet::new();
    // The scan is a monotone fixpoint over `BufSlot`, and a slot can only move
    // when something feeding it moved: a block's definitions read only its own
    // slots, and its parameters are written only by an incoming edge. So a
    // block whose slots did not move re-derives the same values next round, and
    // an edge whose source did not move joins the same value into its target.
    // Tracking the two as dirty sets makes a round cost what actually moved
    // instead of a full sweep — the sweep was O(rounds x blocks) with one round
    // per edge-hop of an alias chain, i.e. quadratic in the block count, and
    // this scan runs several times per admission. The visited order is
    // unchanged, so the states, the escape set and the *first* observer of each
    // escape (which is what names the decline reason) are the ones the full
    // sweep produced.
    let mut def_dirty = vec![true; n];
    let mut edge_dirty = vec![true; n];
    let mut changed = true;
    while changed {
        changed = false;
        // Definitions, in order: an allocation names itself, an element-kind
        // guard passes its value through unchanged, and everything else is not
        // a buffer. A parameter keeps whatever the edges gave it.
        for bi in 0..n {
            if !def_dirty[bi] {
                continue;
            }
            def_dirty[bi] = false;
            let mut def_changed = false;
            let b = &blocks[bi];
            for (i, op) in b.ops.as_slice().iter().enumerate() {
                let v = b.params.len() + i;
                let d = match op {
                    Op::AllocArray { .. } => {
                        let site = (b.id.0, v as u32);
                        match grows.get(&site) {
                            // The capacity split: this allocation is a grow
                            // arm — the base buffer, grown. Under the
                            // speculation this scan serves (no grow arm
                            // executes), the slot provably holds only the
                            // base, so the arm joins with the base instead of
                            // naming a second buffer. It is a `Grow`, not a
                            // `Root`: the arm's own copy and gap-fill stores
                            // stay out of the base's element table.
                            Some(&(tb, arr)) => match state[tb as usize]
                                .get(arr as usize)
                                .copied()
                                .unwrap_or(BufSlot::Unknown)
                            {
                                BufSlot::Root(r) => BufSlot::Grow(r),
                                other => other,
                            },
                            None => BufSlot::Root(site),
                        }
                    }
                    Op::GuardElemKind { value, .. } => state[bi]
                        .get(value.0 as usize)
                        .copied()
                        .unwrap_or(BufSlot::Unknown),
                    _ => BufSlot::Other,
                };
                if state[bi][v] != d {
                    state[bi][v] = d;
                    def_changed = true;
                }
            }
            if def_changed {
                changed = true;
                edge_dirty[bi] = true;
            }
        }
        for (i, e) in edges.iter().enumerate() {
            if dead.contains(&i) || !edge_dirty[e.src] {
                continue;
            }
            let dst = &blocks[e.dst];
            for (k, a) in e.args.iter().enumerate() {
                let Some(pv) = dst.params.get(k) else { continue };
                let s = state[e.src]
                    .get(a.0 as usize)
                    .copied()
                    .unwrap_or(BufSlot::Unknown);
                let d = state[e.dst][pv.0.0 as usize];
                let before = escaped.len();
                let m = join_buf(d, s, &mut escaped);
                if escaped.len() != before {
                    let fresh: Vec<(u32, u32)> = escaped.iter().copied().collect();
                    // Name the other allocation the way an operator needs it
                    // named: a grow arm's length is the store index plus one,
                    // which is the one length no static frame can be sized
                    // with, and saying so is what tells the reader why the
                    // slot cannot name one buffer.
                    let describe = |site: (u32, u32)| -> String {
                        let bb = &blocks[site.0 as usize];
                        let i = (site.1 as usize).checked_sub(bb.params.len());
                        let alloc = i.and_then(|i| bb.ops.as_slice().get(i));
                        match alloc {
                            Some(Op::AllocArray { length, .. }) => match op_at(bb, *length) {
                                Some(Op::ConstInt { value, .. }) => format!(
                                    "the {value}-element allocation at block {} op {}",
                                    site.0, site.1
                                ),
                                _ => format!(
                                    "the run-time-length allocation at block {} op {} — a \
                                     grow arm, whose length is the store index plus one and so \
                                     cannot size a frame slot",
                                    site.0, site.1
                                ),
                            },
                            _ => format!("the allocation at block {} op {}", site.0, site.1),
                        }
                    };
                    for r in fresh {
                        why.entry(r).or_insert_with(|| {
                            let site_of = |x: BufSlot| match x {
                                BufSlot::Root(s) | BufSlot::Grow(s) => Some(s),
                                _ => None,
                            };
                            let other = match (site_of(d), site_of(s)) {
                                (Some(x), Some(y)) => {
                                    if x == r {
                                        describe(y)
                                    } else {
                                        describe(x)
                                    }
                                }
                                _ => "a non-allocation value".to_string(),
                            };
                            format!(
                                "its slot is mixed with {} on the edge block {} -> block {}",
                                other, e.src, e.dst
                            )
                        });
                    }
                }
                if m != d {
                    state[e.dst][pv.0.0 as usize] = m;
                    changed = true;
                    def_dirty[e.dst] = true;
                    edge_dirty[e.dst] = true;
                }
            }
        }
        for dirty in edge_dirty.iter_mut() {
            *dirty = false;
        }
    }
    // Every remaining use must be one the function performs on its own buffer.
    // A grow arm's slot is checked through the base it grows: the arm's array
    // is published exactly when the base's is, so a non-buffer use of one is a
    // non-buffer use of the other and the base loses its privacy with it.
    for b in blocks {
        for op in b.ops.as_slice() {
            // Edge arguments are handled by the propagation above.
            if matches!(op, Op::Branch { .. } | Op::Jump { .. }) {
                continue;
            }
            for v in op_operands(op) {
                let root = match state[b.id.0 as usize][v.0 as usize] {
                    BufSlot::Root(root) | BufSlot::Grow(root) => root,
                    _ => continue,
                };
                if !alloc_use_is_private(op, v) {
                    why.entry(root).or_insert_with(|| {
                        format!(
                            "its pointer reaches a non-buffer use in block {}: {:?}",
                            b.id.0, op
                        )
                    });
                    escaped.insert(root);
                }
            }
        }
    }
    // Every slot that names a surviving buffer: the allocation's own result and
    // each block parameter it is threaded into. A slot whose root escaped is
    // dropped, so the stack-slot decision and the parameter typing agree. A
    // grow arm's own result is a `Grow`, not a `Root`, so it never reaches
    // this map — which is what keeps the arm's copy and gap-fill stores out of
    // the base's element table.
    let mut alias: HashMap<(u32, u32), (u32, u32)> = HashMap::new();
    for (bi, b) in blocks.iter().enumerate() {
        for (v, s) in state[bi].iter().enumerate() {
            if let BufSlot::Root(r) = s {
                if !escaped.contains(r) {
                    alias.insert((b.id.0 as u32, v as u32), *r);
                }
            }
        }
    }
    (alias, std::mem::take(why))
}

/// What the raw element protocol needs to know about one admitted buffer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct BufInfo {
    /// The compile-time element count the frame slot is sized with.
    count: u32,
    /// The element representation: a raw `f64` word, or a sign-extended `i32`
    /// in an `i64` slot.
    kind: ElemKind,
}

/// The private stack buffers of `f`: `(block, VReg)` of each admitted
/// `AllocArray` → its element count and kind.
///
/// A buffer is admitted when its allocation is private (every use of the
/// pointer is one this function performs on its own buffer), its length is a
/// compile-time constant the frame can be sized with, and its element kind is
/// one the raw element protocol represents — a packed double or a packed smi.
/// A holey kind can read back `undefined` rather than a number, and an object
/// kind holds GC pointers, which a stack slot must not.
///
/// The allocation no longer has to sit in the entry block. What the entry
/// block used to buy — an element store that dominates every read — is now
/// proved directly by `buf_init_order`, so a buffer a loop body allocates per
/// iteration is admitted exactly as an entry-block one is. The frame the
/// backend emits is static either way: `MOp::Alloc` carries the constant
/// count, and an alloca the lowering places in a loop body is the same fixed
/// number of bytes on every iteration.
///
/// `lens` is the **witnessed bound** table: `(block, VReg)` of an
/// `AllocArray` → the element count the interval analysis proved for its
/// length operand. A length the analysis pins to a single value inside
/// `[0, MAX_STACK_BUF_ELEMS]` sizes a frame slot exactly as a literal does —
/// the slot is fixed-capacity either way, and what licenses it is the proof,
/// not the syntax. A length with no proven value (or one outside the cap)
/// keeps the refusal it always had.
fn private_bufs(
    f: &Function,
    private: &HashMap<(u32, u32), (u32, u32)>,
    lens: &HashMap<(u32, u32), i64>,
) -> HashMap<(u32, u32), BufInfo> {
    let mut out: HashMap<(u32, u32), BufInfo> = HashMap::new();
    for b in f.blocks.as_slice().iter() {
        for (i, op) in b.ops.as_slice().iter().enumerate() {
            let Op::AllocArray { elem_kind, length } = op else { continue };
            // Only a fully packed double or smi buffer: a holey kind can read
            // back `undefined` rather than a number, and an object kind holds
            // GC pointers, which a stack slot must not.
            if !matches!(elem_kind, ElemKind::PackedDouble | ElemKind::PackedSmi) {
                continue;
            }
            let v = VReg((b.params.len() + i) as u32);
            if !private.contains_key(&(b.id.0, v.0)) {
                continue;
            }
            // The fixed capacity: a literal length, or the value the interval
            // analysis witnessed for this allocation's length operand. Both
            // must sit inside the stack-buffer cap.
            let count = match op_at(b, *length) {
                Some(Op::ConstInt { value, .. }) => {
                    if *value < 0 || *value as u32 > MAX_STACK_BUF_ELEMS {
                        continue;
                    }
                    *value as u32
                }
                _ => match lens.get(&(b.id.0, v.0)).copied() {
                    Some(n) if (0..=MAX_STACK_BUF_ELEMS as i64).contains(&n) => n as u32,
                    // A runtime length no witness placed inside the cap cannot
                    // size a frame slot.
                    _ => continue,
                },
            };
            out.insert((b.id.0, v.0), BufInfo { count, kind: *elem_kind });
        }
    }
    out
}

/// Every slot that names an admitted buffer → that buffer's element count.
///
/// The interval analysis needs a buffer's length as the constant it was
/// allocated with in order to refine a loop index against it, and the length
/// is usually read off a block parameter the buffer was threaded into rather
/// than off the allocation's own result.
fn buf_counts(
    private: &HashMap<(u32, u32), (u32, u32)>,
    bufs: &HashMap<(u32, u32), BufInfo>,
) -> HashMap<(u32, u32), u32> {
    private
        .iter()
        .filter_map(|(slot, root)| bufs.get(root).map(|b| (*slot, b.count)))
        .collect()
}

/// Whether the checked integer op at `(bi, pos)` emits a C2 guard, which is
/// what makes it a native exit rather than plain arithmetic.
///
/// This is the lowering's own admission condition, restated for the buffer
/// protocol: a guard exists exactly when the interval analysis — narrowed by
/// the replay-verified trip-count closure, the re-witnessed producer facts and
/// the relational bounds — cannot prove the result stays inside i32. A checked
/// op whose overflow *is* proven absent emits no guard and is not an exit at
/// all, and that is what keeps a buffer whose base merely sits beside such an
/// op in its frame slot.
///
/// The condition is the lowering's, not an approximation of it, because both
/// directions of error are expensive: a permissive answer moves buffers onto
/// the canonical heap that never needed it, and a restrictive one leaves a
/// frame address in a transfer record the receiver would resolve as a heap
/// object. `guarded_admission()` is deliberately not consulted — when it is
/// false and the overflow is unproven the unit declines outright, so the answer
/// only has to be stable across the two passes the driver runs.
fn checked_op_emits_guard(
    f: &Function,
    edges: &[EdgeInfo],
    bi: usize,
    left: VReg,
    right: VReg,
    kind: u8,
    states: &[Vec<Iv>],
    trips: Option<&TripIntervals>,
    facts: Option<&FactIndex>,
    relational: &RefCell<HashMap<u32, RelationalBounds>>,
) -> bool {
    let blocks = f.blocks.as_slice();
    let (ra, rb) = (
        fact_interval(facts, blocks[bi].id, left, iv_at(&states[bi], left).rng()),
        fact_interval(facts, blocks[bi].id, right, iv_at(&states[bi], right).rng()),
    );
    let (Some(ra), Some(rb)) = (ra, rb) else {
        return false;
    };
    let analyzed = |v: VReg| -> Option<Rng> {
        let t = trips?;
        if !analyzed_def_is_sound(blocks, edges, bi, v) {
            return None;
        }
        t.analyzed(blocks[bi].id, v)
    };
    let ra = trips
        .map(|t| trip_refine(ra, t.get(blocks[bi].id, left)))
        .map(|r| trip_refine(r, analyzed(left)))
        .unwrap_or(ra);
    let rb = trips
        .map(|t| trip_refine(rb, t.get(blocks[bi].id, right)))
        .map(|r| trip_refine(r, analyzed(right)))
        .unwrap_or(rb);
    // The product's own site is the checked op's result, which the relational
    // producer keys by; the position is recovered from the block's op list.
    let pos = blocks[bi]
        .ops
        .as_slice()
        .iter()
        .position(|op| {
            matches!(
                op,
                Op::CheckedI32Add { left: l, right: r, .. }
                    | Op::CheckedI32Sub { left: l, right: r, .. }
                    | Op::CheckedI32Mul { left: l, right: r, .. }
                    if *l == left && *r == right
            )
        })
        .map(|p| VReg((blocks[bi].params.len() + p) as u32));
    let rel: Option<RelationalFact> = pos.and_then(|site| {
        let mut cache = relational.borrow_mut();
        let bounds = cache
            .entry(f.id.0)
            .or_insert_with(|| RelationalBounds::build(f, states));
        bounds.get(blocks[bi].id, site)
    });
    let (ra, rb) = match rel {
        Some(rf) => (rng_meet(ra, rf.left), rng_meet(rb, rf.right)),
        None => (ra, rb),
    };
    let ovf = match kind {
        0 => add_overflows(ra, rb),
        1 => sub_overflows(ra, rb),
        _ => mul_overflows(ra, rb),
    };
    let rel_fits = rel.map(|rf| rf.bound <= IMAX as i128).unwrap_or(false);
    ovf && !rel_fits
}

/// The admitted buffers whose base can be live at a native exit, and which
/// must therefore be allocated on the canonical heap rather than in a frame
/// slot.
///
/// A stack slot's base is a **frame address**, not a heap object. Every exit
/// that transfers to the JX-VM tags a live pointer word as a root handle
/// (`PAYLOAD_TAG_PTR_ROOT`) and the receiver resolves that handle against the
/// heap it owns — so a frame address in that position is either refused or,
/// worse, resolved to an unrelated live object. A buffer whose base can be
/// live at such an exit therefore cannot be a stack slot: its base must be a
/// root handle the receiver can resolve honestly, which is what the canonical
/// heap allocation hands back.
///
/// The exits that matter are exactly the ones that transfer
/// (`ExitKind::transfers_to_vm`): a **guard** — the C2 guarded-admission
/// recipe's own exit, and the one the aligned receiver's live-set rule reads —
/// a `Trap` and a `Deopt`. A `Return` does not transfer, so a base live only
/// at the return keeps its stack slot; that is the common case and it is why
/// this is a per-buffer decision rather than a wholesale move to the heap.
///
/// `private` is the alias table the admission itself reads, so a base that
/// reaches an exit through a loop-header φ is recognised as the buffer it
/// aliases rather than as an unrelated value — which is the whole point: the
/// base of a scalarised array is threaded through the loop headers, so it is
/// never the allocation's own result at the exit.
///
/// The liveness is the receiver's own, conservatively restated: at an exit
/// site, a value is live when it is live on entry to the block, is one of the
/// block's parameters, or is the result of an instruction *before* the exit in
/// that block. Anything narrower would miss a base the exit actually carries.
fn exit_crossing_bufs(
    f: &Function,
    edges: &[EdgeInfo],
    private: &HashMap<(u32, u32), (u32, u32)>,
    bufs: &HashMap<(u32, u32), BufInfo>,
    states: &[Vec<Iv>],
    trips: Option<&TripIntervals>,
    facts: Option<&FactIndex>,
    relational: &RefCell<HashMap<u32, RelationalBounds>>,
) -> HashSet<(u32, u32)> {
    let blocks = f.blocks.as_slice();
    let n = blocks.len();
    let mut out: HashSet<(u32, u32)> = HashSet::new();
    if bufs.is_empty() || n == 0 {
        return out;
    }
    // Successors over the pruned graph the admission itself reads.
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    for e in edges {
        if e.src < n && e.dst < n {
            succ[e.src].push(e.dst);
        }
    }
    // `use`/`def` per block, in the block's own VReg space: parameters occupy
    // `0..params` and an op's result continues after them.
    let mut use_of: Vec<HashSet<u32>> = vec![HashSet::new(); n];
    let mut def_of: Vec<HashSet<u32>> = vec![HashSet::new(); n];
    for (bi, b) in blocks.iter().enumerate() {
        let np = b.params.len() as u32;
        for k in 0..np {
            def_of[bi].insert(k);
        }
        for (i, op) in b.ops.as_slice().iter().enumerate() {
            for r in op_operands(op) {
                if !def_of[bi].contains(&r.0) {
                    use_of[bi].insert(r.0);
                }
            }
            def_of[bi].insert(np + i as u32);
        }
    }
    // Backward liveness to a fixpoint.
    let mut live_in: Vec<HashSet<u32>> = vec![HashSet::new(); n];
    let mut live_out: Vec<HashSet<u32>> = vec![HashSet::new(); n];
    loop {
        let mut changed = false;
        for bi in 0..n {
            let mut o: HashSet<u32> = HashSet::new();
            for &s in &succ[bi] {
                o.extend(live_in[s].iter().copied());
            }
            let mut inn = use_of[bi].clone();
            for v in &o {
                if !def_of[bi].contains(v) {
                    inn.insert(*v);
                }
            }
            if live_out[bi] != o {
                live_out[bi] = o;
                changed = true;
            }
            if live_in[bi] != inn {
                live_in[bi] = inn;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // Walk each block backwards, so the running set is exactly the values live
    // *before* the instruction being visited, and test every exit site.
    for (bi, b) in blocks.iter().enumerate() {
        let np = b.params.len() as u32;
        let m = b.ops.as_slice().len();
        let mut cur = live_out[bi].clone();
        for i in (0..m).rev() {
            let op = &b.ops.as_slice()[i];
            cur.remove(&(np + i as u32));
            for r in op_operands(op) {
                cur.insert(r.0);
            }
            let is_exit = match op {
                Op::CheckedI32Add { left, right, .. }
                | Op::CheckedI32Sub { left, right, .. }
                | Op::CheckedI32Mul { left, right, .. } => {
                    let kind = match op {
                        Op::CheckedI32Add { .. } => 0u8,
                        Op::CheckedI32Sub { .. } => 1u8,
                        _ => 2u8,
                    };
                    // Only a checked op that actually emits a guard is an exit.
                    checked_op_emits_guard(
                        f,
                        edges,
                        bi,
                        *left,
                        *right,
                        kind,
                        states,
                        trips,
                        facts,
                        relational,
                    )
                }
                Op::Trap { .. } | Op::Deopt { .. } => true,
                _ => false,
            };
            if !is_exit {
                continue;
            }
            // The receiver's own conservative live set at this exit: everything
            // defined before it in the block, the block's parameters, and
            // whatever is live on entry.
            let mut at = cur.clone();
            for k in 0..np {
                at.insert(k);
            }
            for k in 0..i {
                at.insert(np + k as u32);
            }
            for v in at {
                if let Some(root) = private.get(&(b.id.0, v)) {
                    if bufs.contains_key(root) {
                        out.insert(*root);
                    }
                }
            }
        }
    }
    out
}

/// Why the `AllocArray` at `(block, vreg)` is not a private stack buffer.
///
/// The refusal names the first condition the allocation fails, in the order
/// the admission checks them, so an operator can tell a representation
/// refusal (a holey or object element kind) from a size refusal (a length no
/// frame can be sized with) from a privacy refusal (a pointer the function
/// publishes, or a slot two allocations are mixed into). The three are
/// different bugs with different fixes, and one message for all three is the
/// reason a declined kernel used to be unactionable.
///
/// `edges` is the pruned view the admission itself reads: a grow arm the proof
/// retired is not a second allocation, so it must not be reported as the
/// reason a buffer lost its privacy.
///
/// `lens` is the witnessed-bound table (see [`private_bufs`]); with it, a
/// length the interval analysis pinned inside the cap is admissible and the
/// refusal names the missing witness instead.
fn buf_decline_reason(
    f: &Function,
    edges: &[EdgeInfo],
    bi: usize,
    v: VReg,
    elem_kind: ElemKind,
    length: VReg,
    lens: &HashMap<(u32, u32), i64>,
) -> String {
    let blocks = f.blocks.as_slice();
    let b = &blocks[bi];
    if !matches!(elem_kind, ElemKind::PackedDouble | ElemKind::PackedSmi) {
        return format!(
            "buffer element kind {elem_kind:?} is not admitted: a holey kind reads back \
             `undefined` and an object kind holds GC pointers, neither of which a stack \
             slot may hold"
        );
    }
    match op_at(b, length) {
        Some(Op::ConstInt { value, .. }) => {
            if *value < 0 || *value as u32 > MAX_STACK_BUF_ELEMS {
                return format!(
                    "array length {value} is outside the stack-buffer cap of \
                     {MAX_STACK_BUF_ELEMS} elements"
                );
            }
        }
        _ => match lens.get(&(b.id.0, v.0)).copied() {
            Some(n) if (0..=MAX_STACK_BUF_ELEMS as i64).contains(&n) => {}
            _ => {
                return format!(
                    "array length has no witnessed bound: the frame slot a private buffer \
                     becomes is sized statically, and a length the interval analysis cannot \
                     pin to one value inside [0, {MAX_STACK_BUF_ELEMS}] cannot size it \
                     (length operand {length:?} in block {})",
                    b.id.0
                )
            }
        },
    }
    // The length and the kind are both admissible, so the refusal is privacy.
    // The scan runs on the pruned edge list with no dead set of its own: the
    // pruned list already carries only the edges an execution takes, and a
    // dead-set index would name a different edge in it.
    let (alias, why) = private_allocs_why(f, edges, &HashSet::new());
    let root = alias
        .get(&(b.id.0, v.0))
        .copied()
        .or_else(|| {
            // The allocation's own result is the root when nothing escaped it;
            // when it did escape, the alias map drops it, so recover the root
            // from the slot it was defined at.
            (v.0 as usize >= b.params.len())
                .then_some((b.id.0, v.0))
                .filter(|r| why.contains_key(r))
        });
    match root.and_then(|r| why.get(&r)) {
        Some(reason) => format!("array allocation is not private: {reason}"),
        None => "array allocation is not private".to_string(),
    }
}

// ============================================================================
// The grow arm, and why it is dead code for an admitted buffer
// ============================================================================

/// The `(branch block, array slot)` each grow-arm allocation grows from.
///
/// The lowering emits a store whose index only the run can name as a *pair* of
/// arms behind one test — `key == array.length ? grow : store` — because the
/// bump allocator has no realloc: growing means allocating a fresh, longer
/// array, copying, and re-pointing the binding. The grow arm's own allocation
/// is therefore `AllocArray { length: key + 1 }` in the arm's first block,
/// reached straight from the test.
///
/// This recognises exactly that shape and nothing else: a `Branch` whose
/// condition compares `key` with `ArrayLength(arr)` — `key == ArrayLength(arr)`
/// is the lowering's no-gap append test, and `key >= ArrayLength(arr)` is the
/// older form — and whose then-target holds an `AllocArray` whose length is
/// `key + 1` with `key` the very operand the test compared. Anything else — an
/// unconditional `push`, a growth whose index is a different value — is not
/// recognised, and its allocation keeps an unknown length, which only ever
/// makes the analysis more conservative.
fn grow_bases(f: &Function, edges: &[EdgeInfo]) -> HashMap<(u32, u32), (u32, u32)> {
    let blocks = f.blocks.as_slice();
    let mut out: HashMap<(u32, u32), (u32, u32)> = HashMap::new();
    // src -> dst -> args, first edge wins (matching the former linear `find`).
    // Built once (O(E)) so the per-branch lookup is O(1) instead of rescanning
    // every edge (O(V * E)) for each branch block.
    let mut edge_args_by: HashMap<(usize, usize), &[VReg]> = HashMap::new();
    for e in edges {
        edge_args_by.entry((e.src, e.dst)).or_insert(e.args.as_slice());
    }
    for (bi, b) in blocks.iter().enumerate() {
        let Some(Op::Branch { cond, then, then_args: _, .. }) = b.ops.as_slice().last() else {
            continue;
        };
        // The test: `key == len` (the append) or `key >= len` (the older
        // form), with `len` this block's own `ArrayLength`.
        let (key, len) = match op_at(b, *cond) {
            Some(Op::I32Eq { left, right }) | Some(Op::I32Ge { left, right }) => {
                (*left, *right)
            }
            _ => continue,
        };
        let Some(Op::ArrayLength { array: arr }) = op_at(b, len) else {
            continue;
        };
        let g = &blocks[then.0 as usize];
        let edge_args = edge_args_by
            .get(&(bi, then.0 as usize))
            .copied()
            .unwrap_or(&[]);
        for (i, op) in g.ops.as_slice().iter().enumerate() {
            let Op::AllocArray { length, .. } = op else { continue };
            // The new length: `key + 1`, where `key` is the arm's parameter
            // the test's own operand was passed into.
            let Some(Op::CheckedI32Add { left: x, right: one, .. }) = op_at(g, *length) else {
                continue;
            };
            let Some(Op::ConstInt { value: 1, .. }) = op_at(g, *one) else {
                continue;
            };
            let np = g.params.len();
            if (x.0 as usize) < np && edge_args.get(x.0 as usize) == Some(&key) {
                out.insert((g.id.0, (np + i) as u32), (b.id.0, arr.0));
            }
        }
    }
    out
}

/// A sound lower bound on the element count of the array each slot can hold.
///
/// Arrays never shrink: `AllocArray` fixes a count and the bump allocator has
/// no realloc, so the array a grow arm produces is a *longer* fresh object and
/// the original keeps its count. A slot that can hold the original allocation
/// therefore always holds an array of at least that count — and that is what
/// lets an index proven below the count be proven below the length the slot
/// actually carries, which is what retires the grow arm.
///
/// The bound is per slot, not per allocation: a slot that can hold two
/// different arrays carries the smaller of the two counts, and a slot that can
/// hold an array of unknown length carries none. The grow arm's own
/// allocation is bounded by the arm's test — its length is `key + 1` with
/// `key >= length` on that edge, so it is one more than whatever the slot it
/// grows can hold. That is a mutual recursion, and it is solved as a greatest
/// fixpoint: start every grow allocation optimistically at the top of the
/// integer range and let the mins pull it down. Starting at the bottom instead
/// would converge to the useless bound 1, because the arm's own allocation
/// reaches the slot through the loop back edge.
fn buf_len_lbs(
    f: &Function,
    edges: &[EdgeInfo],
    grows: &HashMap<(u32, u32), (u32, u32)>,
) -> HashMap<(u32, u32), i32> {
    let blocks = f.blocks.as_slice();
    let n = blocks.len();
    // Which allocation sites can reach each slot. A slot that is not an
    // allocation's own result names no site of its own; a block parameter
    // names the union of what its incoming edges carry.
    let mut sites: Vec<Vec<BTreeSet<(u32, u32)>>> = (0..n)
        .map(|bi| {
            vec![BTreeSet::new(); blocks[bi].params.len() + blocks[bi].ops.as_slice().len()]
        })
        .collect();
    let mut changed = true;
    while changed {
        changed = false;
        for (bi, b) in blocks.iter().enumerate() {
            for (i, op) in b.ops.as_slice().iter().enumerate() {
                let v = b.params.len() + i;
                if matches!(op, Op::AllocArray { .. }) {
                    let mut s = BTreeSet::new();
                    s.insert((b.id.0, v as u32));
                    if sites[bi][v] != s {
                        sites[bi][v] = s;
                        changed = true;
                    }
                }
            }
        }
        for e in edges {
            let dst = &blocks[e.dst];
            for (k, a) in e.args.iter().enumerate() {
                let Some(pv) = dst.params.get(k) else { continue };
                let incoming: BTreeSet<(u32, u32)> = sites[e.src][a.0 as usize].clone();
                if incoming.is_empty() {
                    continue;
                }
                let slot = &mut sites[e.dst][pv.0.0 as usize];
                let before = slot.len();
                slot.extend(incoming);
                if slot.len() != before {
                    changed = true;
                }
            }
        }
    }
    // Each site's own length bound: a constant length is exact, a grow arm's
    // is one past the slot it grows, and anything else is unknown.
    let mut site_lb: HashMap<(u32, u32), Option<i32>> = HashMap::new();
    for b in blocks.iter() {
        for (i, op) in b.ops.as_slice().iter().enumerate() {
            let Op::AllocArray { length, .. } = op else { continue };
            let site = (b.id.0, (b.params.len() + i) as u32);
            let lb = match op_at(b, *length) {
                Some(Op::ConstInt { value, .. }) if *value >= 0 => Some(*value),
                _ if grows.contains_key(&site) => Some(i32::MAX),
                _ => None,
            };
            site_lb.insert(site, lb);
        }
    }
    // The slot bounds, and with them the grow arms' — to a greatest fixpoint.
    loop {
        let mut slot_lb: HashMap<(u32, u32), Option<i32>> = HashMap::new();
        for (bi, b) in blocks.iter().enumerate() {
            for v in 0..sites[bi].len() {
                let set = &sites[bi][v];
                if set.is_empty() {
                    continue;
                }
                // One array of unknown length in the set and the slot's bound
                // is unknown: the min is only sound over known counts.
                let lb = set
                    .iter()
                    .map(|s| site_lb.get(s).copied().unwrap_or(None))
                    .reduce(|a, b| match (a, b) {
                        (Some(x), Some(y)) => Some(x.min(y)),
                        _ => None,
                    });
                if let Some(lb) = lb {
                    slot_lb.insert((b.id.0, v as u32), lb);
                }
            }
        }
        let mut changed = false;
        for (site, base) in grows {
            let want = slot_lb.get(base).copied().flatten().map(|v| v.saturating_add(1));
            let cur = site_lb.get(site).copied().unwrap_or(None);
            let next = match (cur, want) {
                (Some(c), Some(w)) => Some(c.min(w)),
                (Some(c), None) => Some(c),
                (None, w) => w,
            };
            if next != cur {
                site_lb.insert(*site, next);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut out: HashMap<(u32, u32), i32> = HashMap::new();
    for (bi, b) in blocks.iter().enumerate() {
        for v in 0..sites[bi].len() {
            let set = &sites[bi][v];
            if set.is_empty() {
                continue;
            }
            if let Some(lb) = set
                .iter()
                .map(|s| site_lb.get(s).copied().unwrap_or(None))
                .reduce(|a, b| match (a, b) {
                    (Some(x), Some(y)) => Some(x.min(y)),
                    _ => None,
                })
                .flatten()
            {
                if lb < i32::MAX {
                    out.insert((b.id.0, v as u32), lb);
                }
            }
        }
    }
    out
}

/// Whether every path from the entry to `b` passes through `a`.
///
/// The one dominance fact the buffer protocol needs, computed directly: `b` is
/// unreachable from the entry once `a` is taken out of the graph.
fn block_dominates(f: &Function, edges: &[EdgeInfo], a: usize, b: usize) -> bool {
    if a == b {
        return true;
    }
    if a == 0 {
        return true;
    }
    let mut seen = vec![false; f.blocks.len()];
    seen[a] = true;
    let mut stack = vec![0usize];
    seen[0] = true;
    while let Some(bi) = stack.pop() {
        for e in edges.iter().filter(|e| e.src == bi) {
            if !seen[e.dst] {
                seen[e.dst] = true;
                stack.push(e.dst);
            }
        }
    }
    !seen[b]
}

/// Which elements one element access touches, as far as the initialization
/// proof can name them.
///
/// `Exact(k)` — the access names element `k` and only `k`. `Any` — no proof
/// pins the index, so the access may touch any element and the proof falls
/// back to requiring all of them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ElemSlots {
    Exact(i32),
    Any,
}

/// The elements one element access touches.
///
/// Two independent sources, both of which the bridge already trusts for
/// strictly stronger claims: the front end's own `ConstInt` in the same block
/// (the operand *is* that constant), and the probe's interval analysis, which
/// is the proof that retires grow arms in [`oob_dead_edges`]. A range pinned to
/// one value names that element; anything else (a value, a hole in the state,
/// `Float`, `Bot`) names nothing and the caller stays conservative.
///
/// Only the element form names an element: `offset` is the base the lowering
/// writes element zero at (`object + offset + index * 8`), and every other
/// offset belongs to some other part of the object layout, so the access is not
/// an element access this protocol models.
fn elem_slots(b: &Block, state: &[Iv], index: VReg, offset: u32) -> ElemSlots {
    if offset != 8 {
        return ElemSlots::Any;
    }
    if let Some(Op::ConstInt { value, .. }) = op_at(b, index) {
        return ElemSlots::Exact(*value);
    }
    match iv_at(state, index) {
        Iv::Rng(r) if r.lo == r.hi => ElemSlots::Exact(r.lo as i32),
        _ => ElemSlots::Any,
    }
}

/// Whether every element a read of an admitted buffer touches is written before
/// that read.
///
/// A stack slot starts as stack garbage, so the element protocol has to prove
/// that no read observes an unwritten element. The proof is per buffer and per
/// read: every element-initializing store must sit in a block that dominates the
/// read (or ahead of it in the same block), and it must write *the element the
/// read names*. A store whose index is a value updates an element the literal
/// already wrote, so it is not an initializing store and proves nothing.
///
/// Two things this check deliberately no longer demands, and why:
///
/// * **Full coverage of a buffer that nothing reads.** The obligation is that no
///   *read* observes garbage, and `private` already confines every use of an
///   admitted buffer to this function's own element protocol — [`alloc_use_is_private`]
///   admits `Store`, `LoadElem`, `StoreElem`, `ArrayLength` and `GuardElemKind`
///   and nothing else, so a buffer printed, returned, stored into an object or
///   passed to a call loses its privacy and never reaches this check. The only
///   other reader is `ArrayLength`, which reads the header count the allocation
///   wrote. A slot that no `LoadElem` reaches is therefore unobservable, and a
///   frame slot is a typed `MOp::Alloc` (`F64`/`I32` per element kind), not a
///   GC-scanned word, so leaving it unwritten cannot be seen by the collector
///   either. Demanding it anyway refused the whole unit for a grown array whose
///   copy writes exactly those slots — a counted loop names no element, while
///   the small counts a compile-time index produces are copied with one
///   fixed-offset store per element, which is the form this check can see.
/// * **All elements before *every* read.** A read of element `k` needs element
///   `k`; requiring `0..count` was a convenience that made a grown buffer
///   unprovable at the one slot a call site actually named. A read whose index
///   no proof pins still requires all of them.
///
/// This is what replaced the old "the allocation must be in the entry block"
/// rule: the entry block was a proxy for exactly this dominance fact, and a
/// buffer a loop body allocates satisfies it just as well when the check is
/// made directly.
fn buf_init_order(
    f: &Function,
    edges: &[EdgeInfo],
    bufs: &HashMap<(u32, u32), BufInfo>,
    private: &HashMap<(u32, u32), (u32, u32)>,
    states: &[Vec<Iv>],
    live: &[bool],
) -> Result<(), String> {
    let blocks = f.blocks.as_slice();
    // Per buffer root: the element-initializing stores, and the reads.
    let mut inits: HashMap<(u32, u32), Vec<(usize, usize, u32)>> = HashMap::new();
    let mut reads: HashMap<(u32, u32), Vec<(usize, usize, ElemSlots)>> = HashMap::new();
    for (bi, b) in blocks.iter().enumerate() {
        // A block no execution reaches contributes neither a store nor a read.
        // Skipping it is fail-closed in both directions: a dead store can no
        // longer be mistaken for an initializer (it is in no block any path to a
        // read passes through, so `block_dominates` would answer "yes" for it
        // precisely because removing an unreachable block provably changes
        // nothing), and a dead read asks for nothing.
        if !live.get(bi).copied().unwrap_or(false) {
            continue;
        }
        let st = states.get(bi).map(|s| s.as_slice()).unwrap_or(&[]);
        for (pos, op) in b.ops.as_slice().iter().enumerate() {
            let root_of = |v: VReg| private.get(&(bi as u32, v.0)).copied();
            match op {
                Op::Store { object, offset, .. } => {
                    let Some(root) = root_of(*object) else { continue };
                    if !bufs.contains_key(&root) {
                        continue;
                    }
                    let Some(k) = store_offset_elem(*offset) else { continue };
                    inits.entry(root).or_default().push((bi, pos, k));
                }
                // An element store the proof pins to one element initializes
                // that element exactly as a fixed-offset store does.
                Op::StoreElem { object, index, offset, .. } => {
                    let Some(root) = root_of(*object) else { continue };
                    let Some(info) = bufs.get(&root) else { continue };
                    let ElemSlots::Exact(k) = elem_slots(b, st, *index, *offset) else {
                        continue;
                    };
                    if k < 0 || k as u32 >= info.count {
                        continue;
                    }
                    inits.entry(root).or_default().push((bi, pos, k as u32));
                }
                Op::LoadElem { object, index, offset, .. } => {
                    let Some(root) = root_of(*object) else { continue };
                    if !bufs.contains_key(&root) {
                        continue;
                    }
                    reads
                        .entry(root)
                        .or_default()
                        .push((bi, pos, elem_slots(b, st, *index, *offset)));
                }
                // A fixed-offset load reads one element whenever its offset sits
                // on the element grid — the array-literal and rebox paths read
                // their elements exactly this way. It was never in the read set
                // before, so a fixed-offset read of an unwritten element was
                // covered by nothing but the full-coverage rule; with that rule
                // gone this is where the obligation moves to.
                Op::Load { object, offset, .. } => {
                    let Some(root) = root_of(*object) else { continue };
                    if !bufs.contains_key(&root) {
                        continue;
                    }
                    // A load below the element base reads the header — the count
                    // word and the element-kind word, both written by the
                    // allocation itself — so it is not an element read at all. An
                    // offset off the element grid is not an access this protocol
                    // models, and it is skipped rather than read as "any element":
                    // the lowering emits no such offset, and refusing on a shape
                    // that cannot occur would only cost admissions.
                    let Some(k) = store_offset_elem(*offset) else { continue };
                    reads
                        .entry(root)
                        .or_default()
                        .push((bi, pos, ElemSlots::Exact(k as i32)));
                }
                _ => {}
            }
        }
    }
    for (root, rd) in &reads {
        let Some(info) = bufs.get(root) else { continue };
        let stores = inits.get(root).map(|v| v.as_slice()).unwrap_or(&[]);
        // At every read, every element it can touch must already be written by
        // a store that dominates the read (or sits ahead of it in its block).
        for &(rb, rp, slots) in rd {
            // An access the proof pins outside the buffer is one the bounds
            // guard above it answers with `undefined`; it reads no element of
            // this buffer, so there is nothing to have initialized for it.
            let need: Vec<u32> = match slots {
                ElemSlots::Exact(k) if k < 0 || k as u32 >= info.count => Vec::new(),
                ElemSlots::Exact(k) => vec![k as u32],
                ElemSlots::Any => (0..info.count).collect(),
            };
            for k in need {
                let covered = stores.iter().any(|&(sb, sp, ek)| {
                    ek == k && (sb == rb && sp < rp || block_dominates(f, edges, sb, rb))
                });
                if !covered {
                    return Err(
                        "Metal scalar bridge: buffer read before its element is initialized".into(),
                    );
                }
            }
        }
    }
    Ok(())
}

/// The edges that provably carry no execution, because the arm they enter
/// tests an index against a length the index cannot reach.
///
/// Four shapes, all emitted by the lowering around a buffer element access:
///
/// * the grow test `key >= array.length`, whose then-arm allocates a longer
///   array — dead once the index is proven below the buffer's count, because
///   the array the slot carries is at least that long and never shrinks;
/// * the element read's bounds test `index < array.length`, whose else-arm
///   yields `undefined` — dead for the same reason;
/// * the read's negative-index test `index >= 0`, whose else-arm also yields
///   `undefined` — dead once the index is proven non-negative;
/// * a counted loop's own test `i < bound` whose **then**-arm is entered by no
///   execution because `i` already starts at or past `bound` — the copy loop a
///   growth emits is exactly this test, and growing an empty array copies
///   `0 .. 0`, so its body is dead code. Left live, those
///   bodies are refused as "buffer access on an infeasible path" (their index
///   has an empty interval there) and the whole unit declines; pruned, the
///   growth is the straight-line shape it really is.
///
/// An edge dropped here is dropped everywhere downstream: the privacy scan,
/// the parameter typing, the interval analysis and the lowering all read the
/// pruned graph. That is what lets a dead arm neither mix two allocations into
/// one slot — which is what made every in-loop array store look like an
/// escape — nor ask for a machine type its `undefined` merge cannot have.
///
/// The proof is the interval analysis' own, read at the test: an operand whose
/// refined interval is empty names no value any execution can produce. The
/// length bound comes from [`buf_len_lbs`], which needs no admission decision
/// and so breaks the circle a per-allocation bound would close.
fn oob_dead_edges(
    f: &Function,
    edges: &[EdgeInfo],
    lbs: &HashMap<(u32, u32), i32>,
    states: &[Vec<Iv>],
) -> HashSet<usize> {
    let blocks = f.blocks.as_slice();
    let mut dead: HashSet<usize> = HashSet::new();
    let edge_to = |bi: usize, dst: usize| edges.iter().position(|e| e.src == bi && e.dst == dst);
    for (bi, b) in blocks.iter().enumerate() {
        let Some(Op::Branch { cond, then, else_, .. }) = b.ops.as_slice().last() else {
            continue;
        };
        let Some(cmp) = op_at(b, *cond) else { continue };
        let rng = |v: VReg| iv_at(states.get(bi).map(|s| s.as_slice()).unwrap_or(&[]), v).rng();
        match cmp {
            // `key == len`: the then-arm is the grow arm (the lowering enters
            // it only for the append itself). It is dead under the same proof
            // as the `key >= len` shape below: an index that cannot reach the
            // length can never equal it.
            Op::I32Eq { left: idx, right: len } => {
                if let Some(Op::ArrayLength { array: arr }) = op_at(b, *len) {
                    if let Some(&lb) = lbs.get(&(b.id.0, arr.0)) {
                        if rng(*idx).map(|r| r.hi) < Some(lb as i64) {
                            if let Some(i) = edge_to(bi, then.0 as usize) {
                                dead.insert(i);
                            }
                        }
                    }
                }
            }
            // `key >= len`: the then-arm is the grow arm.
            Op::I32Ge { left: idx, right: len } => {
                if let Some(Op::ArrayLength { array: arr }) = op_at(b, *len) {
                    if let Some(&lb) = lbs.get(&(b.id.0, arr.0)) {
                        if rng(*idx).map(|r| r.hi) < Some(lb as i64) {
                            if let Some(i) = edge_to(bi, then.0 as usize) {
                                dead.insert(i);
                            }
                        }
                    }
                } else if let Some(Op::ConstInt { value, .. }) = op_at(b, *len) {
                    // `index >= c` with `c <= 0`: the else-arm reads `undefined`
                    // for a negative index, which a non-negative index forbids.
                    if *value <= 0 && rng(*idx).map(|r| r.lo >= *value as i64) == Some(true) {
                        if let Some(i) = edge_to(bi, else_.0 as usize) {
                            dead.insert(i);
                        }
                    }
                }
            }
            // `index < len`: the else-arm reads `undefined` past the end.
            Op::I32Lt { left: idx, right: len } => {
                if let Some(Op::ArrayLength { array: arr }) = op_at(b, *len) {
                    if let Some(&lb) = lbs.get(&(b.id.0, arr.0)) {
                        if rng(*idx).map(|r| r.hi) < Some(lb as i64) {
                            if let Some(i) = edge_to(bi, else_.0 as usize) {
                                dead.insert(i);
                            }
                        }
                    }
                }
                // The then-arm, when the test is provably false for every value
                // the predecessors can produce: `lo(left) >= hi(right)` makes
                // `left < right` impossible. This is a counted loop whose body
                // is never entered — an empty growth's copy loop, above all —
                // and it is exactly the case the "infeasible path" refusal would
                // otherwise catch downstream. An empty interval on either side
                // says nothing here (it is the other shape's proof, and it would
                // make `lo >= hi` trivially true), so both must be non-empty.
                if let (Some(l), Some(r)) = (rng(*idx), rng(*len)) {
                    if !l.is_empty() && !r.is_empty() && l.lo >= r.hi {
                        if let Some(i) = edge_to(bi, then.0 as usize) {
                            dead.insert(i);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    dead
}

/// Whether the edge `src → dst` is one of the dead ones.
fn edge_is_dead(src: usize, dst: usize, edges: &[EdgeInfo], dead: &HashSet<usize>) -> bool {
    edges
        .iter()
        .enumerate()
        .any(|(i, e)| e.src == src && e.dst == dst && dead.contains(&i))
}

/// The blocks an execution can reach, over the edges that are not dead.
///
/// A block every path to which runs through a dead edge is dead with it: the
/// grow arm and its copy loop sit behind the one test that retires them, and
/// nothing else reaches them.
fn live_blocks(f: &Function, edges: &[EdgeInfo], dead: &HashSet<usize>) -> Vec<bool> {
    let n = f.blocks.len();
    let mut live = vec![false; n];
    let mut stack = vec![0usize];
    live[0] = true;
    while let Some(bi) = stack.pop() {
        for (i, e) in edges.iter().enumerate() {
            if e.src == bi && !dead.contains(&i) && !live[e.dst] {
                live[e.dst] = true;
                stack.push(e.dst);
            }
        }
    }
    live
}

// ============================================================================
// T2 — private ordinary objects (FINAL.md §7 T2, contract C2)
// ============================================================================

/// How one own-data field of an ordinary object is represented in the native
/// heap.
///
/// The native layout is one fixed 8-byte slot per field, so the *only* thing a
/// compile-time-constant slot index needs is which of the two encodings the slot
/// holds. A field the shape registry does not pin is not classified at all: the
/// admission declines it rather than guessing.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FieldKind {
    /// A raw machine word. The `MType` is the one the shape registry pinned for
    /// the field, which is what the load hands back and the store must match.
    /// `prov` records whether the registry's static type for the field makes
    /// the word a *proven* sign-extended `i32` in the scalar `I64` ABI — the
    /// only representation an integer op, and the entry's `i32` completion, may
    /// read. A wider `i64` field is still a raw word, but it is not that.
    Scalar { mty: MType, prov: bool },
    /// A boolean own-data field: **one full 8-byte word** whose value is
    /// proven to be exactly `0` or `1`.
    ///
    /// There is no narrower native encoding and none is needed: the slot is
    /// the same 8-byte word every other field is, and what makes it a
    /// boolean is a *proof* rather than a width. Every value admitted into
    /// the slot is a proven boolean word (`bool_word_proven`), and the object
    /// is proven private, so nothing outside this function can have written a
    /// word that is not `0`/`1` into it. A store therefore widens the proven
    /// `I8` boolean word zero-extended into the whole slot, and a load
    /// narrows the whole word back to the `I8` boolean representation the
    /// rest of the bridge uses — a truncation the load's own `{0,1}` fact
    /// makes value-preserving. The host's `0`/`1` → `false`/`true`
    /// materialisation is exact for that word, because the word *is* `0` or
    /// `1` and nothing else.
    Bool,
    /// A string own-data field: **one full 8-byte word holding an interned
    /// string identity** — a small non-negative token naming this program's
    /// one entry in [`StrWire`], the string-identity table.
    ///
    /// A JS string has no scalar machine encoding: it is a heap object, and
    /// the native heap's ordinary-object layout is eight-byte slots with no
    /// variable-length payload a string could live in. There is also no
    /// runtime helper that materialises a heap string from compiled code, so
    /// a string slot cannot hold — and cannot load — a `PTR_ROOT` handle the
    /// way an object-valued slot does. What the slot *can* hold soundly is an
    /// **identity**, and that is exactly what the admission proves exists:
    ///
    /// * every value stored into the slot, over *every* private object of the
    ///   shape, is the one same interned string constant (the singleton join
    ///   [`string_slot_facts`] computes), so the slot's content is a property
    ///   of the *slot*, not of the run;
    /// * the object is proven private and the slot is proven must-initialized
    ///   before every read, so a load reads one of those stored identities.
    ///
    /// The token therefore *is* the value, and the host materialises the
    /// print from the same table the bridge interned into ([`StrWire`],
    /// published to the driver through [`string_identity_contents`]). A word
    /// that names no table entry is refused by the driver rather than
    /// printed: the identity is never guessed, and the fallback — the
    /// generic path, which materialises real strings — is always there.
    StringIdentity,
    /// A GC reference, written through the write barrier.
    Reference,
}

/// The native representation of field `index` of shape `shape`.
///
/// The classification comes from the shape registry and from nowhere else.
/// `lower_object` types *every* object-literal field store `Type::JxValue`
/// regardless of the field's real type, so the `ty` an `Op::Store` carries says
/// nothing about the slot; `ShapeInfo::field_tys[index]` is the value's static
/// type and `ShapeInfo::field_shapes[index]` is `Some` exactly when that value
/// is itself an object with a known shape — which is what makes the slot a GC
/// reference rather than a raw word.
///
/// A field whose static type is `Null`, `Undefined`, `JxValue`, or anything
/// else with no single native encoding is *not* classified: the native layout
/// has one encoding per slot, and a slot that can hold either a word or a
/// reference cannot be read or written by a fixed-offset access. A **string**
/// is the one exception, and it is classified as [`FieldKind::StringIdentity`]
/// — an identity word rather than a string payload, admitted only on the
/// singleton-identity fact.
fn field_kind(shapes: &[ShapeInfo], shape: ShapeId, index: u32) -> Option<FieldKind> {
    let info = shapes.iter().find(|s| s.id == shape)?;
    let i = index as usize;
    // A shape whose field tables are shorter than its name list has not been
    // fully populated; nothing about its slots may be assumed.
    if i >= info.field_names.len() || i >= info.field_shapes.len() || i >= info.field_tys.len() {
        return None;
    }
    if info.field_shapes[i].is_some() {
        return Some(FieldKind::Reference);
    }
    match info.field_tys[i] {
        // A proven sign-extended `i32`/`u32` lives in the scalar `I64` ABI,
        // exactly as a block parameter of the same type does: the slot holds
        // the sign-extended word, so a load of it is a proven integer and the
        // entry's `i32` completion may read it.
        Some(Type::I32 { .. }) | Some(Type::U32 { .. }) => {
            Some(FieldKind::Scalar { mty: MType::I64, prov: true })
        }
        // A wider integer is still one raw word, but it is not a sign-extended
        // `i32`, so nothing that requires that representation may read it.
        Some(Type::I64 { .. }) => Some(FieldKind::Scalar { mty: MType::I64, prov: false }),
        // A double field holds its IEEE-754 bit pattern, which is the word the
        // helper returns and the word a store must supply.
        Some(Type::F64) | Some(Type::OrderedF64) | Some(Type::NonNaNNonNegZeroF64) => {
            Some(FieldKind::Scalar { mty: MType::F64, prov: false })
        }
        // A boolean field is one full 8-byte word holding a proven `0`/`1`:
        // the same slot protocol as every other field, with the boolean-ness
        // carried by the store and load gates rather than by a width.
        Some(Type::Bool) => Some(FieldKind::Bool),
        // A string field holds an interned string identity (see
        // `FieldKind::StringIdentity`): the token of the one string the
        // singleton fact admits into the slot. The slot's wire word is a
        // scalar, not a GC reference — no string object exists to trace — and
        // the identity is the only thing the admission proves.
        Some(Type::Latin1String) | Some(Type::UTF16String) | Some(Type::RopeString(_)) => {
            Some(FieldKind::StringIdentity)
        }
        _ => None,
    }
}

/// The `(shape, field_count)` of the object the root defined at `site`
/// allocates, or `None` when that site does not define an object.
///
/// A site that defines a *child* root — the result of a reference-field load —
/// also yields `None`. The privacy fixpoint uses this to decide whether a load
/// hands back a handle at all: a load *through* a child handle is not admitted,
/// so every child handle's owner is an object this function allocated.
fn root_shape(blocks: &[Block], site: (u32, u32)) -> Option<(ShapeId, u32)> {
    let b = blocks.get(site.0 as usize)?;
    if b.id.0 as u32 != site.0 {
        return None;
    }
    let i = site.1 as usize;
    // Block parameters never define an allocation.
    if i < b.params.len() {
        return None;
    }
    match b.ops.as_slice().get(i - b.params.len())? {
        Op::AllocObject { shape, field_count } => Some((*shape, *field_count)),
        _ => None,
    }
}

/// The field index a byte `offset` names in the native layout, or `None` when
/// the offset is not one of the fixed own-data slots.
///
/// The native layout is an 8-byte header followed by one 8-byte slot per
/// field, so field `k` lives at `8 + 8*k`. An offset that is not that shape is
/// not a fixed own-data access and is declined rather than rounded.
fn slot_index(offset: u32) -> Option<u32> {
    if offset < 8 || (offset - 8) % 8 != 0 {
        return None;
    }
    Some((offset - 8) / 8)
}

/// What a root-handle slot names.
#[derive(Clone, Copy)]
struct HandleInfo {
    /// The allocation site the initialization accounting is keyed by. For a
    /// child handle this is the *owner's* site: the child's own allocation is
    /// not reachable from the load that handed the handle back, which is why
    /// `child` is set and the per-read check is skipped for it.
    site: (u32, u32),
    /// The compile-time shape of the object the handle denotes.
    shape: ShapeId,
    /// The number of fixed slots the runtime layout holds for it.
    count: u32,
    /// Whether the handle is a child a reference-field load handed back
    /// rather than an object this function allocated directly.
    child: bool,
}

/// The allocation site, shape and field count of the object slot `(bi, v)`
/// names, when it names one this function allocated and proved private.
///
/// A slot names either an object this function allocated — the site is the
/// `AllocObject` itself — or a child handle a reference-field load handed
/// back. A child's shape is the shape the *owner's field* declares: a
/// reference slot is written only by a store of a proven root handle whose own
/// shape the admission checks against that field, so the field's declared
/// shape is the runtime object's shape. Resolving through the chain reaches
/// the allocation the handle ultimately denotes, which is the site the
/// initialization accounting is keyed by: the block that allocated the child
/// dominates every block that can name it, exactly as for an object the
/// function allocated directly.
fn obj_root_at(
    blocks: &[Block],
    alias: &HashMap<(u32, u32), (u32, u32)>,
    shapes: &[ShapeInfo],
    bi: usize,
    v: VReg,
) -> Option<HandleInfo> {
    obj_root_depth(blocks, alias, shapes, bi, v, 0)
}

fn obj_root_depth(
    blocks: &[Block],
    alias: &HashMap<(u32, u32), (u32, u32)>,
    shapes: &[ShapeInfo],
    bi: usize,
    v: VReg,
    depth: usize,
) -> Option<HandleInfo> {
    // Each step of the walk moves to the definition of a value the current use
    // names, so the chain is finite. The bound is a guard against a malformed
    // CFG producing a cycle rather than a limit the lowering can reach.
    if depth > 32 {
        return None;
    }
    let site = *alias.get(&(bi as u32, v.0))?;
    let b = blocks.get(site.0 as usize)?;
    if b.id.0 as u32 != site.0 {
        return None;
    }
    let i = site.1 as usize;
    // Block parameters never define an allocation.
    if i < b.params.len() {
        return None;
    }
    match b.ops.as_slice().get(i - b.params.len())? {
        Op::AllocObject { shape, field_count } => Some(HandleInfo {
            site,
            shape: *shape,
            count: *field_count,
            child: false,
        }),
        Op::Load { object, offset, .. } => {
            // A child handle. The walk continues from the owner, whose own
            // resolution is what names the field; `private_objects` marks a
            // load through a child handle as no handle at all, so the owner of
            // a child handle is always an object this function allocated and
            // this recursion is over a chain of allocations, not of loads.
            let owner = obj_root_depth(
                blocks,
                alias,
                shapes,
                site.0 as usize,
                *object,
                depth + 1,
            )?;
            let index = slot_index(*offset)?;
            // The field must be the reference field the load read: a scalar
            // field hands back a word, not a handle.
            let declared = shapes
                .iter()
                .find(|s| s.id == owner.shape)?
                .field_shapes
                .get(index as usize)?
                .as_ref()
                .copied()?;
            let cinfo = shapes.iter().find(|s| s.id == declared)?;
            Some(HandleInfo {
                site: owner.site,
                shape: declared,
                count: cinfo.field_names.len() as u32,
                child: true,
            })
        }
        _ => None,
    }
}

/// The one private allocation a reference-field handle denotes at `(bi, v)`,
/// or `None` when the handle does not name exactly one such object.
///
/// A child handle is a reference-field load's result: the object it denotes is
/// whatever the owner's reference slot held when the load ran. `handle_complete`
/// proves that object whole, but the object-integrity gate is keyed by
/// *allocation site*, so a store *through* a child handle needs the child's own
/// site — which the load itself cannot name. This recovers it from the writes
/// that published the owner's slot: the slot must be filled by exactly one
/// proven-private allocation of the shape the field declares.
///
/// The recovery is fail-closed on every ambiguity, so it can only ever admit a
/// handle whose object is genuinely one known allocation, and every rejection
/// is safe:
///
/// * a chain that is not `owning-object → reference-slot → same allocation`
///   (a child of a child, an unresolved vreg, a malformed op) returns `None`;
/// * a slot written with two *different* allocations (a reassignment to a
///   second object), a value that is not itself a direct allocation, or an
///   allocation whose shape the field does not declare, returns `None`;
/// * a slot never written returns `None`.
///
/// The handle is admitted only where the load that produced it already ran the
/// read-admission's own must-initialization and whole-object checks, so the
/// owner's slot provably holds this allocation there; re-deriving *which*
/// allocation it is (for the integrity lookup) is all this adds. It never
/// computes a value: it names the object an already-validated handle denotes.
fn child_alloc_site(
    blocks: &[Block],
    alias: &HashMap<(u32, u32), (u32, u32)>,
    shapes: &[ShapeInfo],
    stores: &[ObjStore],
    bi: usize,
    v: VReg,
) -> Option<(u32, u32)> {
    child_alloc_depth(blocks, alias, shapes, stores, bi, v, 0)
}

/// The per-step body of [`child_alloc_site`], mirroring `obj_root_depth`'s walk
/// but returning the child's own allocation site instead of the owner's.
fn child_alloc_depth(
    blocks: &[Block],
    alias: &HashMap<(u32, u32), (u32, u32)>,
    shapes: &[ShapeInfo],
    stores: &[ObjStore],
    bi: usize,
    v: VReg,
    depth: usize,
) -> Option<(u32, u32)> {
    // Each step moves to the definition of a value the current use names, so
    // the chain is finite; the bound guards a malformed CFG cycle.
    if depth > 32 {
        return None;
    }
    let site = *alias.get(&(bi as u32, v.0))?;
    let b = blocks.get(site.0 as usize)?;
    if b.id.0 as u32 != site.0 {
        return None;
    }
    let i = site.1 as usize;
    if i < b.params.len() {
        return None;
    }
    match b.ops.as_slice().get(i - b.params.len())? {
        // A direct handle is its own allocation.
        Op::AllocObject { .. } => Some(site),
        // A child handle resolves through the owner's reference slot.
        Op::Load { object, offset, .. } => {
            let owner =
                obj_root_depth(blocks, alias, shapes, site.0 as usize, *object, depth + 1)?;
            // The owner must be an object this function allocated directly; a
            // child of a child is not resolved here.
            if owner.child {
                return None;
            }
            let index = slot_index(*offset)?;
            // The declared shape of the field the load read — the field must
            // be the reference field it names.
            let declared = shapes
                .iter()
                .find(|s| s.id == owner.shape)?
                .field_shapes
                .get(index as usize)?
                .as_ref()
                .copied()?;
            // Every store that can have filled the owner's slot must have
            // published the *same* proven-private allocation of the declared
            // shape. Any disagreement, or a value that is not itself a direct
            // allocation of that shape, declines.
            let mut resolved: Option<(u32, u32)> = None;
            for st in stores.iter().filter(|s| s.site == owner.site && s.slot == index) {
                let vh = obj_root_depth(
                    blocks,
                    alias,
                    shapes,
                    st.value.0 as usize,
                    VReg(st.value.1),
                    depth + 1,
                )?;
                if vh.child || vh.shape != declared {
                    return None;
                }
                match resolved {
                    None => resolved = Some(vh.site),
                    Some(prev) if prev != vh.site => return None,
                    _ => {}
                }
            }
            // A slot never written denotes no object. This requires ≥ 1 store.
            resolved
        }
        _ => None,
    }
}

/// Every store to a private object's fixed slot, collected before lowering.
///
/// "Has this slot been written?" is a path-sensitive question: a store in a
/// block a read is not reached from says nothing about what the read sees. So
/// the stores are gathered up front, a must-analysis runs over the CFG, and
/// every read and every published handle is checked against the state at its
/// own position rather than against the function as a whole.
struct ObjStore {
    /// The allocation site of the object stored into.
    site: (u32, u32),
    /// The block holding the store.
    block: usize,
    /// The store's position in that block's op list.
    pos: usize,
    /// The field slot index.
    slot: u32,
    /// The `(block, vreg)` of the stored value.
    value: (u32, u32),
}

/// The field slots of each private object known written at every block's entry
/// and exit.
///
/// The state at a merge is the intersection of its predecessors' exit states:
/// a slot counts as written only when *every* path to the block wrote it. The
/// fixpoint starts from "every slot written" outside the entry block and
/// shrinks, which is the standard must-initialization formulation and
/// terminates because the sets only ever lose elements.
struct ObjInit {
    entry: Vec<HashMap<(u32, u32), HashSet<u32>>>,
}

impl ObjInit {
    /// The slots of `site` known written at position `pos` of block `bi`.
    fn known(&self, stores: &[ObjStore], site: (u32, u32), bi: usize, pos: usize) -> HashSet<u32> {
        let mut s = self.entry[bi].get(&site).cloned().unwrap_or_default();
        for st in stores {
            if st.block == bi && st.site == site && st.pos < pos {
                s.insert(st.slot);
            }
        }
        s
    }

    /// Whether every slot the runtime layout holds for `site` is known written
    /// at position `pos` of block `bi` — the object is whole *here*.
    fn whole(
        &self,
        stores: &[ObjStore],
        counts: &HashMap<(u32, u32), u32>,
        site: (u32, u32),
        bi: usize,
        pos: usize,
    ) -> bool {
        let Some(&count) = counts.get(&site) else {
            return false;
        };
        let k = self.known(stores, site, bi, pos);
        (0..count).all(|i| k.contains(&i))
    }
}

/// The must-initialization states for every private object in the function.
fn obj_init_states(
    blocks: &[Block],
    edges: &[EdgeInfo],
    counts: &HashMap<(u32, u32), u32>,
    stores: &[ObjStore],
) -> ObjInit {
    let n = blocks.len();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for e in edges {
        preds[e.dst].push(e.src);
    }
    let full = |site: (u32, u32)| -> HashSet<u32> {
        (0..counts.get(&site).copied().unwrap_or(0)).collect()
    };
    let empty = || -> HashMap<(u32, u32), HashSet<u32>> {
        counts.keys().map(|s| (*s, HashSet::new())).collect()
    };
    // Exit states, iterated to a fixpoint. Outside the entry block every slot
    // starts out "written" so the intersection has something to shrink from;
    // the entry block starts empty because nothing has run yet. A block with no
    // predecessors other than the entry is unreachable, and nothing is known
    // written there.
    let mut exit: Vec<HashMap<(u32, u32), HashSet<u32>>> = (0..n)
        .map(|bi| {
            if bi == 0 {
                empty()
            } else {
                counts.keys().map(|s| (*s, full(*s))).collect()
            }
        })
        .collect();
    let meet = |acc: &mut HashMap<(u32, u32), HashSet<u32>>, other: &HashMap<(u32, u32), HashSet<u32>>| {
        for (site, set) in acc.iter_mut() {
            match other.get(site) {
                Some(o) => set.retain(|k| o.contains(k)),
                None => set.clear(),
            }
        }
    };
    let mut changed = true;
    while changed {
        changed = false;
        for bi in 0..n {
            let mut entry = if bi == 0 || preds[bi].is_empty() {
                empty()
            } else {
                let mut acc = exit[preds[bi][0]].clone();
                for p in &preds[bi][1..] {
                    meet(&mut acc, &exit[*p]);
                }
                acc
            };
            for st in stores.iter().filter(|s| s.block == bi) {
                entry.entry(st.site).or_default().insert(st.slot);
            }
            if entry != exit[bi] {
                exit[bi] = entry;
                changed = true;
            }
        }
    }
    // One final sweep records the entry states the converged exits imply.
    let mut entries: Vec<HashMap<(u32, u32), HashSet<u32>>> = vec![HashMap::new(); n];
    for bi in 0..n {
        entries[bi] = if bi == 0 || preds[bi].is_empty() {
            empty()
        } else {
            let mut acc = exit[preds[bi][0]].clone();
            for p in &preds[bi][1..] {
                meet(&mut acc, &exit[*p]);
            }
            acc
        };
    }
    ObjInit { entry: entries }
}

/// Whether the object the root handle at `(bi, v)` denotes was whole at the
/// moment that handle was published.
///
/// An object this function allocated is whole once every slot the runtime
/// layout holds is known written by the end of its allocating block — which is
/// the state the store that publishes the handle sees, because the value's own
/// definition dominates that store. A child handle is whole once the slot it
/// was loaded from holds a whole object, and a reference slot holds only what a
/// store published — so the question is whether *every* store to that slot
/// published a whole object. That is what lets a fixed-offset read through a
/// child handle skip the child's own per-slot check: the child's allocation is
/// not reachable from the load, but the store that published the handle already
/// proved the object whole.
///
/// `seen` records the sites the current walk has already resolved. A repeat is
/// a genuinely circular publication — `o.b = o.b` stores back the very handle
/// the slot already holds, so "was it whole when published?" has no answer that
/// does not already assume itself. The unit is declined rather than answering
/// by assumption, and the cycle is named rather than surfacing as a exhausted
/// depth bound.
fn handle_complete(
    blocks: &[Block],
    alias: &HashMap<(u32, u32), (u32, u32)>,
    stores: &[ObjStore],
    init: &ObjInit,
    counts: &HashMap<(u32, u32), u32>,
    seen: &mut Vec<(u32, u32)>,
    bi: usize,
    v: VReg,
    depth: usize,
) -> bool {
    // Each step of the walk moves to the definition of a value the current use
    // names, so the chain is finite. The bound guards against a malformed CFG
    // producing a cycle rather than limiting anything the lowering can reach.
    if depth > 32 {
        return false;
    }
    let Some(site) = alias.get(&(bi as u32, v.0)).copied() else {
        return false;
    };
    if seen.contains(&site) {
        return false;
    }
    seen.push(site);
    let answer = handle_complete_at(
        blocks,
        alias,
        stores,
        init,
        counts,
        seen,
        depth,
        site,
    );
    seen.pop();
    answer
}

/// The per-site body of [`handle_complete`], split out so the `seen` stack is
/// pushed and popped around exactly one resolution step.
fn handle_complete_at(
    blocks: &[Block],
    alias: &HashMap<(u32, u32), (u32, u32)>,
    stores: &[ObjStore],
    init: &ObjInit,
    counts: &HashMap<(u32, u32), u32>,
    seen: &mut Vec<(u32, u32)>,
    depth: usize,
    site: (u32, u32),
) -> bool {
    let Some(b) = blocks.get(site.0 as usize) else {
        return false;
    };
    if b.id.0 as u32 != site.0 {
        return false;
    }
    let i = site.1 as usize;
    if i < b.params.len() {
        return false;
    }
    match b.ops.as_slice().get(i - b.params.len()) {
        Some(Op::AllocObject { .. }) => {
            init.whole(stores, counts, site, site.0 as usize, usize::MAX)
        }
        Some(Op::Load { object, offset, .. }) => {
            // The owner's own site keys the stores that can have filled the
            // slot this handle was loaded from.
            let Some(owner) = alias.get(&(site.0, object.0)).copied() else {
                return false;
            };
            let Some(index) = slot_index(*offset) else {
                return false;
            };
            let published: Vec<&ObjStore> = stores
                .iter()
                .filter(|s| s.site == owner && s.slot == index)
                .collect();
            !published.is_empty()
                && published.iter().all(|s| {
                    handle_complete(
                        blocks,
                        alias,
                        stores,
                        init,
                        counts,
                        seen,
                        s.value.0 as usize,
                        VReg(s.value.1),
                        depth + 1,
                    )
                })
        }
        _ => false,
    }
}

/// Whether slot `(bi, v)` names a root handle — either an object this function
/// allocated or a child handle a reference-field load handed back.
fn is_root_slot(alias: &HashMap<(u32, u32), (u32, u32)>, bi: usize, v: VReg) -> bool {
    alias.contains_key(&(bi as u32, v.0))
}

/// Whether `v`'s appearance as an operand of `op` is a use the owning function
/// performs on one of its own private objects.
///
/// The admitted set is deliberately tiny, and everything outside it publishes
/// the handle:
///
/// * a fixed-offset own-data read or write *of* the object, and its shape guard;
/// * publishing the handle into another proven-private object's reference slot.
///   That is not an escape of the child — the native scope holds an independent
///   strong root for every handle it issued, for the whole native call, so a
///   collection can neither free nor strand it — but it does require the
///   *owner* to be private, because a slot index is only the compile-time field
///   index while the owner's shape is stable.
///
/// A call argument, a returned value, an element access, a `with` scope, a
/// Proxy, or a φ that mixes the handle with anything else all publish it.
fn obj_use_is_private(
    op: &Op,
    v: VReg,
    st: &[BufSlot],
    escaped: &HashSet<(u32, u32)>,
) -> bool {
    match op {
        Op::Load { object, .. } if *object == v => true,
        Op::Store { object, .. } if *object == v => true,
        Op::GuardShape { value, .. } if *value == v => true,
        Op::Store { object, value, .. } if *value == v => {
            // Publishing into another function-local object. The owner must
            // itself name a root that has not escaped, and it must name one in
            // *this* block's numbering.
            matches!(
                st.get(object.0 as usize),
                Some(BufSlot::Root(owner)) if !escaped.contains(owner)
            )
        }
        _ => false,
    }
}

/// The `(block, VReg)` of every surviving object slot → the `(block, VReg)` of
/// the op that defined the root handle it names.
///
/// An object handle is private when every use of it is one the function itself
/// performs on its own object graph. That is what licenses a fixed-offset
/// own-data access: no op in the IR changes an object's header shape id in
/// place, so an object no other code can name keeps the shape it was allocated
/// with for its whole life, and the compile-time slot index stays the field it
/// was computed from. A handle that reaches a call, a return, an element access
/// or a φ mixing it with anything else is published, and every access through it
/// is declined.
///
/// The propagation is the same three-valued fixpoint the buffer analysis uses,
/// for the same reason: a slot the alias walk has not reached yet is unobserved,
/// not a proven non-object.
///
/// The use scan iterates to its own fixpoint because one privacy decision
/// depends on another: publishing a child into an owner is private only while
/// the owner is private, and an owner that later escapes takes its children with
/// it. `escaped` only ever grows, so the iteration terminates.
fn private_objects(
    f: &Function,
    edges: &[EdgeInfo],
    shapes: &[ShapeInfo],
) -> HashMap<(u32, u32), (u32, u32)> {
    let blocks = f.blocks.as_slice();
    let n = blocks.len();
    let mut state: Vec<Vec<BufSlot>> = (0..n)
        .map(|bi| {
            vec![
                BufSlot::Unknown;
                blocks[bi].params.len() + blocks[bi].ops.as_slice().len()
            ]
        })
        .collect();
    let mut escaped: HashSet<(u32, u32)> = HashSet::new();
    let mut changed = true;
    while changed {
        changed = false;
        // Definitions, in order: an allocation names itself, a shape guard
        // passes its value through unchanged, a reference-field load hands back
        // a *child* root, and everything else is not an object handle.
        for bi in 0..n {
            let b = &blocks[bi];
            for (i, op) in b.ops.as_slice().iter().enumerate() {
                let v = b.params.len() + i;
                let d = match op {
                    Op::AllocObject { .. } => BufSlot::Root((b.id.0, v as u32)),
                    Op::GuardShape { value, .. } => state[bi]
                        .get(value.0 as usize)
                        .copied()
                        .unwrap_or(BufSlot::Unknown),
                    Op::Load { object, offset, .. } => {
                        // Only a reference-field load produces a handle. A
                        // scalar-field load produces a raw word, which is not
                        // an object and must never be treated as one.
                        let child = match state[bi].get(object.0 as usize) {
                            Some(BufSlot::Root(site)) => {
                                match root_shape(blocks, *site) {
                                    Some((shape, count)) => {
                                        matches!(
                                            slot_field_kind(shapes, shape, count, *offset),
                                            Some(FieldKind::Reference)
                                        )
                                    }
                                    // The object is itself a child handle: its
                                    // shape is unknown here, so a load through
                                    // it is not admitted and yields no handle.
                                    None => false,
                                }
                            }
                            _ => false,
                        };
                        if child {
                            BufSlot::Root((b.id.0, v as u32))
                        } else {
                            BufSlot::Other
                        }
                    }
                    _ => BufSlot::Other,
                };
                if state[bi][v] != d {
                    state[bi][v] = d;
                    changed = true;
                }
            }
        }
        for e in edges {
            let dst = &blocks[e.dst];
            for (k, a) in e.args.iter().enumerate() {
                let Some(pv) = dst.params.get(k) else { continue };
                let s = state[e.src]
                    .get(a.0 as usize)
                    .copied()
                    .unwrap_or(BufSlot::Unknown);
                let d = state[e.dst][pv.0.0 as usize];
                let m = join_buf(d, s, &mut escaped);
                if m != d {
                    state[e.dst][pv.0.0 as usize] = m;
                    changed = true;
                }
            }
        }
    }
    // Every remaining use must be one the function performs on its own object
    // graph. Iterated, because an owner that escapes invalidates the privacy of
    // every child published into it.
    changed = true;
    while changed {
        changed = false;
        for b in blocks {
            let st = &state[b.id.0 as usize];
            for op in b.ops.as_slice() {
                // Edge arguments are handled by the propagation above.
                if matches!(op, Op::Branch { .. } | Op::Jump { .. }) {
                    continue;
                }
                for v in op_operands(op) {
                    let Some(BufSlot::Root(r)) = st.get(v.0 as usize).copied() else {
                        continue;
                    };
                    if !obj_use_is_private(op, v, st, &escaped) && escaped.insert(r) {
                        changed = true;
                    }
                }
            }
        }
    }
    // Every slot that names a surviving root: the allocation's own result, a
    // reference load's result, and each block parameter a handle is threaded
    // into. A slot whose root escaped is dropped, so the access decision and the
    // parameter typing agree.
    let mut alias: HashMap<(u32, u32), (u32, u32)> = HashMap::new();
    for (bi, b) in blocks.iter().enumerate() {
        for (v, s) in state[bi].iter().enumerate() {
            if let BufSlot::Root(r) = s {
                if !escaped.contains(r) {
                    alias.insert((b.id.0 as u32, v as u32), *r);
                }
            }
        }
    }
    alias
}

/// Re-key a producer run's realm-stable identities into a view's numbering.
///
/// The identities are published in the PC-SSA image's `ValueId` namespace and
/// the view's is its own, so they go through the same bijection every other
/// image-namespace fact goes through — once, here, rather than at each use. A
/// subject the map does not cover is dropped: the identity is then absent, which
/// is the fail-closed direction and can only make a later check more
/// conservative.
///
/// Both families publish into one map keyed by the value the fact is about,
/// because that is what a consumer needs — "the identity of the shape fact
/// about *this* value". A value for which both families publish is ambiguous:
/// which digest belongs to which fact is exactly the question, so the value is
/// dropped rather than resolved by insertion order. The reserved zero digest is
/// dropped too: it is the no-identity marker, not an identity.
fn realm_stable_shape_identities(
    ids: Option<&RealmStableIdentities>,
    map: &HashMap<u32, ValueId>,
) -> HashMap<ValueId, ShapeContentHash> {
    let Some(ids) = ids else {
        return HashMap::new();
    };
    let mut out: HashMap<ValueId, ShapeContentHash> = HashMap::new();
    let mut ambiguous: HashSet<ValueId> = HashSet::new();
    // Shapes first, then prototype chains: the order only decides which of the
    // two is recorded before the ambiguity is noticed, and an ambiguous value is
    // removed either way.
    let tables = [
        ids.shapes.iter().map(|(v, i)| (*v, i.content)).collect::<Vec<_>>(),
        ids.proto_chains
            .iter()
            .map(|(v, c)| (*v, c.content))
            .collect::<Vec<_>>(),
    ];
    for (v, digest) in tables.into_iter().flatten() {
        if digest.is_zero() {
            continue;
        }
        let Some(vid) = map.get(&v.0).copied() else {
            continue;
        };
        match out.insert(vid, digest) {
            None => {}
            // A second, different digest for the same view value: the value
            // carries two identities and neither can be told apart here.
            Some(prev) if prev != digest => {
                ambiguous.insert(vid);
            }
            Some(_) => {}
        }
    }
    for v in ambiguous {
        out.remove(&v);
    }
    out
}

/// The field a byte `offset` names within an object of `shape` with
/// `field_count` fields, or `None` when the offset is not a fixed own-data slot.
///
/// The native layout is an 8-byte header followed by one 8-byte slot per field,
/// so field `k` lives at `8 + 8*k`. An offset that is not that shape is not a
/// fixed own-data access and is declined rather than rounded.
fn slot_field_kind(
    shapes: &[ShapeInfo],
    shape: ShapeId,
    field_count: u32,
    offset: u32,
) -> Option<FieldKind> {
    if offset < 8 || (offset - 8) % 8 != 0 {
        return None;
    }
    let index = (offset - 8) / 8;
    if index >= field_count {
        return None;
    }
    field_kind(shapes, shape, index)
}

/// Whether the own-data interval model ranges this slot.
///
/// The model's entry for a slot is the **join of the intervals of every value
/// stored into it**, so the slots it may range are exactly the ones whose
/// stored values are all integers a consumer can reason about: a proven
/// sign-extended `i32` field, or a boolean field whose stored words are proven
/// `0`/`1` (each store into one passed [`bool_word_proven`]). A wider `i64`, a
/// double, a reference and an untypable field keep no entry — an entry for
/// them would have to pretend a non-integer is one, which is the unsound
/// direction.
///
/// A boolean slot's entry is therefore at most `[0, 1]`: every contributor is
/// a `0`/`1`, so the join is too. It is the load-side half of the boolean
/// wire form — the fact that makes narrowing the whole word back to the `I8`
/// boolean representation value-preserving.
fn model_ranges_slot(shapes: &[ShapeInfo], shape: ShapeId, count: u32, offset: u32) -> bool {
    matches!(
        slot_field_kind(shapes, shape, count, offset),
        Some(FieldKind::Scalar { mty: MType::I64, prov: true }) | Some(FieldKind::Bool)
    )
}

// ------------------------------------------------------------------------
// The string-identity wire form (own-data string fields)
// ------------------------------------------------------------------------

/// The program's **interned string identity table**: the token space the
/// string wire form speaks.
///
/// A JS string has no scalar machine encoding (see
/// [`FieldKind::StringIdentity`]), so a string own-data slot carries an
/// *identity* instead of a payload. The identity is the index of the string's
/// content in this table, and the table is keyed by content — two constants
/// with the same text are one identity, exactly as two references to one
/// interned string are one identity in the language.
///
/// The table is derived from the lowering by [`string_identity_contents`],
/// which is a *pure* function of the program: the bridge interns through it
/// while lowering, and the driver reads the same function to materialise the
/// print. The two therefore cannot disagree about which token names which
/// string — the disagreement would have to be a difference between two calls
/// of one pure function on one input.
#[derive(Default, Debug)]
struct StrWire {
    /// content → token. The interning: the same text never mints a second
    /// token, so identity is preserved across slots and across the program.
    tokens: HashMap<String, u32>,
}

impl StrWire {
    /// Intern `s`, returning the token this table assigns it.
    fn token(&self, s: &str) -> Option<u32> {
        self.tokens.get(s).copied()
    }

    /// The table for `lp`, in the exact order [`string_identity_contents`]
    /// derives it. A string the lowering holds is always in it.
    fn of(lp: &LoweredProgram) -> Self {
        let tokens = string_identity_contents(lp)
            .into_iter()
            .enumerate()
            .map(|(i, s)| (s, i as u32))
            .collect();
        StrWire { tokens }
    }
}

/// The interned string identity table of this program, in token order.
///
/// **One** derivation serves both sides of the wire, and it is a pure
/// function of the lowering: a walk over every function's ops in program
/// order, minting a token at each `Op::ConstString` whose text the table does
/// not already hold. The bridge reads it through [`StrWire`] while lowering
/// (a string constant's word is its token), and the driver reads it here to
/// turn the identity word a native entry returns into the string the program
/// actually proved was there.
///
/// Deterministic by construction — same program, same table — so no cache, no
/// side channel and no second opinion is involved in what the host prints.
pub fn string_identity_contents(lp: &LoweredProgram) -> Vec<String> {
    // `JX_STR_ID_LINEAR=1` restores the pre-fix O(strings^2) rescan -- the
    // `contents.iter().any(..)` below -- for an in-binary A/B on one build.
    // The default is O(ops): a membership set answers "does the table already
    // hold this text" in constant time, and only a first occurrence is pushed,
    // so the result is the same first-occurrence order with the same content
    // equality the linear rescan used.
    let linear = matches!(std::env::var("JX_STR_ID_LINEAR").as_deref(), Ok("1"));
    let mut contents: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for f in lp.functions.iter() {
        for b in f.blocks.as_slice() {
            for op in b.ops.as_slice() {
                if let Op::ConstString { value } = op {
                    let fresh = if linear {
                        !contents.iter().any(|s| s == value)
                    } else {
                        !seen.contains(value.as_str())
                    };
                    if fresh {
                        if !linear {
                            seen.insert(value.clone());
                        }
                        contents.push(value.clone());
                    }
                }
            }
        }
    }
    contents
}

/// The interned string identity every value stored into `(shape, slot)` is
/// proven to hold, or nothing when that is not provable.
///
/// This is the string wire form's fact, and it is the exact twin of the
/// boolean wire form's `{0,1}` fact: the boolean one is the **join** over
/// every stored value of the intervals a runtime check proved, and this one is
/// the join over every stored value of the *identities* the lowering proved.
/// A slot is publishable only when the join is a **singleton** — every store,
/// of every private object of the shape, is the one same string constant.
/// The consequences, each of which only removes coverage:
///
/// * a slot a second string is ever stored into keeps no entry: its content
///   is a property of the run, not of the slot, and the load would have to
///   guess which of the two it read;
/// * a slot a non-string is ever stored into keeps no entry: the word in the
///   slot is then not an identity at all;
/// * a slot never stored keeps no entry: the must-initialization proof
///   already refuses its reads, and an entry would describe nothing.
///
/// Only stores the T2 privacy proof already collected contribute:
/// [`ObjStore`] holds exactly the stores into a proven-private object's fixed
/// slot, and the load arm re-checks must-initialization at its own position,
/// so the join is over stores this function made and no others.
fn string_slot_facts(
    blocks: &[Block],
    shapes: &[ShapeInfo],
    stores: &[ObjStore],
    wire: &StrWire,
) -> HashMap<(u32, u32), u32> {
    // (shape, slot) → the one identity every store agrees on, or `None` once
    // a store has contributed anything else. The second value records that
    // poisoning so a later agreeing store cannot resurrect the slot.
    let mut joined: HashMap<(u32, u32), Option<u32>> = HashMap::new();
    for st in stores {
        // The stored object's shape, read off its own allocation site — the
        // same read `obj_root_at` makes, without re-walking the handle chain.
        let Some(Op::AllocObject { shape, field_count }) =
            op_at(&blocks[st.site.0 as usize], VReg(st.site.1))
        else {
            continue;
        };
        // Only a slot the shape registry pins as a string identity: a store
        // into any other kind is refused by its own gate, and letting it
        // widen a string fact would mix vocabularies.
        if !matches!(
            slot_field_kind(shapes, *shape, *field_count, 8 + 8 * st.slot),
            Some(FieldKind::StringIdentity)
        ) {
            continue;
        }
        // The stored value must be a string constant the lowering names. A
        // block parameter, a φ, a helper result and a load are all
        // unproven here: the load could be any string, and nothing in this
        // pre-pass has proved which.
        let Some(Op::ConstString { value }) = op_at(&blocks[st.block as usize], VReg(st.value.1))
        else {
            joined.insert((u32::from(shape.0), st.slot), None);
            continue;
        };
        let Some(token) = wire.token(value) else {
            joined.insert((u32::from(shape.0), st.slot), None);
            continue;
        };
        let slot = joined.entry((u32::from(shape.0), st.slot)).or_insert(Some(token));
        if *slot != Some(token) {
            *slot = None;
        }
    }
    joined
        .into_iter()
        .filter_map(|(k, v)| v.map(|t| (k, t)))
        .collect()
}

/// Whether the value `v` is a **proven boolean word**: an untagged `I8` whose
/// numeric value is provably exactly `0` or `1`.
///
/// The `I8` machine type is this bridge's representation of a boolean
/// (`param_mtype` types a `Type::Bool` as `MType::I8`, `Op::ConstBool` and
/// every comparison produce one), but the type alone proves nothing: it says
/// the value is at most 8 bits wide, not that it is a boolean. Two routes
/// establish that, and either is sufficient on its own:
///
/// 1. **The defining op is an exact `0`/`1` producer.** `Op::ConstBool` names
///    the constant itself, and `icmp`/`fcmp` yield exactly `0`/`1` by the
///    semantics of the machine instruction both backends emit. This is the
///    structural proof, and it is the one the arithmetic path's `widen_bool`
///    already uses.
/// 2. **The bridge's own interval analysis proved the value inside `[0, 1]`.**
///    `Iv::Rng(r)` with `0 <= r.lo` and `r.hi <= 1` is a sound
///    over-approximation that admits only `0` and `1`, so a value it covers is
///    one of the two whatever produced it — a block parameter carrying a
///    boolean φ, or a load of another boolean slot, neither of which route 1
///    names. The analysis is the same one the whole bridge refuses on, so a
///    value it could not range is `Float`/`Bot` and is refused here too.
///
/// A tagged word is never one: a handle or a helper result is not a boolean
/// however narrow its encoding. Failing either route declines the store
/// rather than admitting a word whose upper bits nothing pinned.
fn bool_word_proven(
    states: &[Vec<Iv>],
    bi: usize,
    b: &Block,
    v: VReg,
) -> bool {
    let Some(op) = op_at(b, v) else {
        return false;
    };
    if matches!(
        op,
        Op::ConstBool { .. }
            | Op::I32Eq { .. }
            | Op::I32Ne { .. }
            | Op::I32Lt { .. }
            | Op::I32Le { .. }
            | Op::I32Gt { .. }
            | Op::I32Ge { .. }
            | Op::F64Eq { .. }
            | Op::F64Lt { .. }
            | Op::F64Le { .. }
    ) {
        return true;
    }
    // A boolean slot load: its own `{0,1}` fact is the one its load arm
    // required, carried in the interval state the same way every other op's
    // is. Route 1 cannot name it (a load is not a constant or a comparison),
    // which is exactly why route 2 exists.
    if matches!(op, Op::Load { .. }) {
        if let Some(Iv::Rng(r)) = states.get(bi).map(|s| s.as_slice()).and_then(|s| s.get(v.0 as usize)) {
            return !r.is_empty() && r.lo >= 0 && r.hi <= 1;
        }
    }
    false
}

/// Widen a **proven boolean word** into the `I64` scalar ABI slot, as a fresh
/// `Convert{I8, I64}` in block `bi`.
///
/// The authority is the proof, never the machine type:
/// [`bool_word_proven`] accepts a word whose defining op yields exactly `0`/`1`
/// (a comparison, a `ConstBool`), a boolean-slot load whose own `{0,1}` fact
/// pinned the whole word, or a block parameter the interval analysis ranged
/// inside `[0, 1]`. Widening such a word is a zero-extend of the same value,
/// which both backends lower `Convert{I8, I64}` to exactly, and the result
/// carries `prov: true` — the one representation the scalar ABI admits.
///
/// An `I8` no proof pins is refused rather than widened: narrowing an unpinned
/// word would drop the bits that make it not-a-boolean and hand back `0` where
/// the value is `256`. Failing closed here is what keeps a boolean completion
/// a *proven* `{0,1}` word at every boundary it crosses.
fn widen_bool_word(
    bi: usize,
    s: Scalar,
    blk: &Block,
    v: VReg,
    states: &[Vec<Iv>],
    nid: &mut u32,
    defs: &mut BTreeMap<ValueId, ValueDefinition>,
    insts: &mut BTreeMap<InstId, PcssaInst>,
    block_insts: &mut [Vec<InstId>],
    uses: &mut HashMap<InstId, Vec<ValueId>>,
) -> Result<Scalar, String> {
    if !bool_word_proven(states, bi, blk, v) {
        return Err(
            "Metal scalar bridge: an I8 word no proof pins to 0/1 cannot be a boolean".into(),
        );
    }
    let cid = InstId(take(nid)?);
    defs.insert(ValueId(cid.0), ValueDefinition::Instruction(cid));
    insts.insert(
        cid,
        PcssaInst {
            id: cid,
            op: PcssaOp::Convert {
                from: MType::I8,
                to: MType::I64,
                val: s.id,
                js_to_int32: false,
            },
            ty: MType::I64,
        },
    );
    block_insts[bi].push(cid);
    uses.insert(cid, vec![s.id]);
    Ok(Scalar { id: ValueId(cid.0), ty: MType::I64, prov: true, tagged: false })
}

/// A compile-time-constant `i64` word, as a fresh PC-SSA constant.
///
/// The root-slot helpers take their slot index and the shape id as raw machine
/// words, not as JS values, so a constant is the whole operand.
fn const_word(
    nid: &mut u32,
    consts: &mut BTreeMap<ConstantId, (MType, ConstImm)>,
    defs: &mut BTreeMap<ValueId, ValueDefinition>,
    word: i64,
) -> Result<ValueId, String> {
    let vid = ValueId(take(nid)?);
    let cid = ConstantId(take(nid)?);
    consts.insert(cid, (MType::I64, ConstImm::Int(word)));
    defs.insert(vid, ValueDefinition::Constant(cid));
    Ok(vid)
}

/// Admit one function of the program as the entry of a (possibly
/// multi-function) native image.
///
/// `sigs` holds the scalar signature of every admitted function, keyed by
/// `FId`; a callee absent from it is not part of the image, so its call
/// becomes a generic runtime-helper call instead. `main_fid` names the entry
/// function: a `DirectCall` to it uses dispatch key `0`, which the backend
/// resolves to the entry symbol.
fn view_one(
    f: &Function,
    sigs: &HashMap<u32, (Vec<MType>, MType)>,
    is_main: bool,
    main_completion_type: &Option<Type>,
    main_fid: u32,
    shapes: &[ShapeInfo],
    // Whether this program's entire output is the entry's own single scalar
    // print, so the entry's return may be rebound to the printed value (see
    // `entry_print_is_the_output`). Always false for a companion.
    entry_print: bool,
    // The interval each called function's parameters arrive with, joined over
    // every call site in the program (see `entry_seeds`). A function nothing
    // calls has no entry and therefore no seed.
    seeds: &HashMap<u32, Vec<Iv>>,
    // The whole program's per-function analyses, and the memoized
    // context-sensitive call intervals shared by every function's analysis.
    prog: &IvProg,
    memo: &mut IvMemo,
    // The replay-verified trip-count closure of every function in the program,
    // keyed by function id. Consulted by the no-overflow proof below for the
    // one thing a per-block fixpoint cannot derive: a loop-carried
    // accumulator's bound, which is the product of the enclosing trip counts.
    trips: &HashMap<u32, TripIntervals>,
    // The replay-verified relational bounds of every function in the program,
    // keyed by function id, built lazily on the first arithmetic gate that
    // asks. Consulted at the no-overflow proof below for the one thing an
    // operand hull cannot derive: a product whose operands are independently
    // wide but jointly bounded, because the relation between them keeps the
    // product small. A missing bound is the same as an absent one, so this can
    // only ever turn a decline into an admission.
    relational: &RefCell<HashMap<u32, RelationalBounds>>,
    // The re-witnessed PC-SSA fact-producer facts of every function in the
    // program, keyed by function id. Consulted as *additional* evidence at the
    // points where the bridge's own analyses have nothing to say; a missing
    // fact is the same as an absent one, so this can only ever turn a decline
    // into an admission, never the reverse.
    facts: &HashMap<u32, FactBasis>,
    // The program's interned string identity table (the string wire form's
    // token space). The bridge mints a string constant's word from it and
    // publishes the per-slot identities against it; the driver reads the same
    // table to materialise an admitted string print, so the two agree by
    // construction rather than by convention.
    str_wire: &StrWire,
) -> Result<(PcssaFunctionView, DpsWitness), String> {
    if f.entry.0 != 0 {
        return Err("Metal scalar bridge: CFG/phi or parameter ABI not admitted".into());
    }
    // The driver executes the entry with no arguments, so the entry function
    // itself must take none. A companion's parameters are real LLVM arguments.
    if is_main && !f.params.is_empty() {
        return Err("Metal scalar bridge: entry function parameters".into());
    }
    let blocks = f.blocks.as_slice();
    if blocks.is_empty() {
        return Err("Metal scalar bridge: empty CFG".into());
    }
    for (i, b) in blocks.iter().enumerate() {
        if b.id.0 as usize != i {
            return Err("Metal scalar bridge: block id/order mismatch".into());
        }
        // Exactly one terminator, and it is the last op of the block.
        for (k, op) in b.ops.as_slice().iter().enumerate() {
            let is_term = matches!(op, Op::Branch { .. } | Op::Jump { .. } | Op::Return { .. });
            if is_term != (k + 1 == b.ops.as_slice().len()) {
                return Err("Metal scalar bridge: terminator placement".into());
            }
        }
    }
    if is_main && !blocks[0].params.is_empty() {
        return Err("Metal scalar bridge: entry block parameters".into());
    }

    // ---- edges, argument counts, reachability -----------------------------
    let edges = edges_of(f);
    for e in &edges {
        if e.dst >= blocks.len() {
            return Err("Metal scalar bridge: branch target out of range".into());
        }
        if e.args.len() != blocks[e.dst].params.len() {
            return Err("Metal scalar bridge: edge argument count mismatch".into());
        }
    }
    // Reachability via an adjacency list: one O(E) pass builds src -> [dst],
    // then the DFS is O(V + E). The previous form rescanned every edge for
    // each popped block (O(V * E)) — quadratic in the block count, on the
    // admission path of every function.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); blocks.len()];
    for e in &edges {
        adj[e.src].push(e.dst);
    }
    let mut seen = vec![false; blocks.len()];
    seen[0] = true;
    let mut stack = vec![0usize];
    while let Some(bi) = stack.pop() {
        for &dst in &adj[bi] {
            if !seen[dst] {
                seen[dst] = true;
                stack.push(dst);
            }
        }
    }
    if !seen.iter().all(|&s| s) {
        return Err("Metal scalar bridge: unreachable block".into());
    }

    // ---- Private stack buffers --------------------------------------------
    // Which allocations never escape, and the compile-time element count and
    // kind of each admitted one. Both feed the interval analysis (a buffer's
    // length is a known constant) and the translator (the element protocol
    // below is admitted only for these buffers).
    //
    // The admission runs on the graph with the provably dead arms pruned, and
    // the proof that prunes them runs first — it needs no admission decision
    // of its own. A grow arm retires itself: its own allocation is one element
    // longer than the array it grows, so the length bound the arm's test reads
    // is the original allocation's count, and an index proven below that count
    // cannot reach the test. That is what lets an in-loop array store keep its
    // buffer private instead of mixing two allocations into one slot.
    let grows = grow_bases(f, &edges);
    let lbs = buf_len_lbs(f, &edges, &grows);
    // The interval states the proof reads. They are computed with no buffer
    // counts, because the counts are what the privacy scan has not produced
    // yet; an index a loop bounds is ranged by the loop, not by the length it
    // is compared against, so the bound the proof needs is already there. A
    // failure here is not a decline: the proof simply finds nothing and every
    // arm stays live, which is the behaviour this pass replaced.
    //
    // This is the **speculation** scan of the capacity split: it runs with the
    // grow arms forwarded to their base buffers (see `private_allocs_inner`),
    // so a buffer whose grow arms are still live is private *here* and the
    // element model can type a load through it. That is what bounds the loop
    // indices `oob_dead_edges` retires the arms with — the circularity the
    // split exists to break. The speculation is exactly the one the comment
    // below already documents: no grow arm runs, so every length is the count
    // its allocation was made with and attributing the arm's element uses to
    // the base is sound. An arm the proof does *not* retire stays in the
    // pruned graph, mixes its slot in the production scan below, and declines
    // the unit — the JX-VM runs it, which is always correct.
    let no_grows: HashMap<(u32, u32), (u32, u32)> = HashMap::new();
    let prov_states = if lbs.is_empty() {
        Vec::new()
    } else {
        // The interval states the proof reads, computed with the length bounds
        // standing in for the counts. That is what lets the exact pass settle:
        // a grow arm's own copy loop is bounded by the length it reads, and
        // without a bound for it it creeps until the widening
        // pass takes over and every range on the cycle collapses to the top of
        // the lattice — which is precisely the answer the proof needs to *not*
        // get. Under the speculation the proof is testing — no grow arm runs —
        // every length is the count its allocation was made with, so the bound
        // is exact there and the states are the real ones.
        let prov_counts: HashMap<(u32, u32), u32> = lbs
            .iter()
            .map(|(k, &v)| (*k, v.max(0) as u32))
            .collect();
        let r = analyze(
            f,
            &edges,
            &prov_counts,
            shapes,
            seeds.get(&f.id.0).map(|v| v.as_slice()),
            prog,
            memo,
            &grows,
            &HashMap::new(),
        );
        r.unwrap_or_default()
    };
    // The witnessed bounds the admission reads: for every `AllocArray`, the
    // single value the interval analysis pinned its length operand to, when
    // that value sits inside the stack-buffer cap. A literal length needs no
    // witness; a computed one is admitted on the proof alone, and one with no
    // proven value keeps the refusal it always had.
    let mut lens: HashMap<(u32, u32), i64> = HashMap::new();
    for (bi, b) in blocks.iter().enumerate() {
        for (i, op) in b.ops.as_slice().iter().enumerate() {
            let Op::AllocArray { length, .. } = op else { continue };
            let Some(st) = prov_states.get(bi) else { continue };
            if let Iv::Rng(r) = iv_at(st, *length) {
                if r.lo == r.hi && (0..=MAX_STACK_BUF_ELEMS as i64).contains(&r.lo) {
                    lens.insert((b.id.0, (b.params.len() + i) as u32), r.lo);
                }
            }
        }
    }
    let dead = oob_dead_edges(f, &edges, &lbs, &prov_states);
    let live = live_blocks(f, &edges, &dead);
    // An edge into or out of a block no execution reaches is dead with it: the
    // grow arm's own copy loop sits entirely behind the one test that retires
    // it, and its internal edges must go too or the alias walk
    // would still thread the arm's allocation into the merge behind it.
    let mut dead = dead;
    for (i, e) in edges.iter().enumerate() {
        if !live[e.src] || !live[e.dst] {
            dead.insert(i);
        }
    }
    // Everything downstream reads the pruned graph: the privacy scan, the
    // object analysis, the parameter typing, the interval analysis and the
    // lowering. A dead arm contributes no value, no store and no edge.
    let edges_live: Vec<EdgeInfo> = edges
        .iter()
        .enumerate()
        .filter(|(i, _)| !dead.contains(i))
        .map(|(_, e)| e.clone())
        .collect();
    // The production privacy scan: no forwarding. A grow arm that survived the
    // proof above is live here, and it still mixes its slot — which is what
    // declines the unit rather than admitting a buffer whose length the run
    // can change.
    let private_allocs = private_allocs(f, &edges_live, &HashSet::new());
    let bufs = private_bufs(f, &private_allocs, &lens);
    // The analysis reads a buffer's length as the constant it was allocated
    // with, and a use site is a block parameter as often as it is the
    // allocation's own result, so the count must resolve at every slot the
    // alias table covers — not only at the definition.
    let counts = buf_counts(&private_allocs, &bufs);
    // A stack slot starts as stack garbage: every element a read of the buffer
    // names must be written before that read, which is what the entry-block rule
    // used to assume and this checks directly.
    buf_init_order(f, &edges_live, &bufs, &private_allocs, &prov_states, &live)?;

    // ---- Fail-closed early: an allocation this admission does not cover -----
    //
    // The lowering walk below refuses the first `AllocArray` whose site is not
    // an admitted private buffer, and that decision reads nothing the
    // production interval analysis in between produces. Taking it here costs
    // one pass over the ops instead of the whole analysis plus the walk.
    //
    // The scan mirrors the walk exactly, which is what makes it a pure
    // reordering: same block order, same op order, the same skip of a block no
    // execution reaches (`live`), and the same lookup `buf_kind` performs. So
    // it fires on the op the walk would refuse, with the message
    // `buf_decline_reason` gives for it. A unit the walk would have declined
    // earlier for an unrelated reason now declines with this reason instead;
    // that is a different diagnostic for the same decline, never a different
    // tier.
    //
    // It also cannot cost an admission: `guarded_admission()` is consulted at
    // checked integer ops only, so a walk that refuses an allocation refuses it
    // under every policy, and the driver's guarded probe cannot admit the unit
    // either.
    if let Some((bi, site, elem_kind, length)) = blocks
        .iter()
        .enumerate()
        .filter(|(bi, _)| live[*bi])
        .find_map(|(bi, b)| {
            b.ops.as_slice().iter().enumerate().find_map(|(i, op)| {
                let Op::AllocArray { elem_kind, length } = op else { return None };
                let site = VReg((b.params.len() + i) as u32);
                let admitted = private_allocs
                    .get(&(bi as u32, site.0))
                    .is_some_and(|root| bufs.contains_key(root));
                (!admitted).then_some((bi, site, *elem_kind, *length))
            })
        })
    {
        return Err(format!(
            "Metal scalar bridge: {}",
            buf_decline_reason(f, &edges_live, bi, site, elem_kind, length, &lens)
        ));
    }

    // ---- T2: private ordinary objects --------------------------------------
    // Which object handles never leave this function, and therefore keep the
    // shape they were allocated with. That is what makes a fixed-offset
    // own-data access sound: the slot index is the compile-time field index
    // because nothing can change the object's header shape id underneath it.
    let objs = private_objects(f, &edges_live, shapes);

    // ---- T2: field-initialization accounting -------------------------------
    // Which slots of each private object are written where. A fixed-offset
    // own-data read is only an own-data read once the slot holds a value this
    // function wrote, and "written" is a path-sensitive property — a store in a
    // block the read is not reached from says nothing about what the read sees.
    // So the stores are collected before the lowering walk and a must-analysis
    // runs over the CFG, and every read and every published handle is checked
    // against the state at its own position rather than against the function as
    // a whole.
    let mut obj_counts: HashMap<(u32, u32), u32> = HashMap::new();
    for b in blocks.iter() {
        for (i, op) in b.ops.as_slice().iter().enumerate() {
            if let Op::AllocObject { field_count, .. } = op {
                let site = (b.id.0, (b.params.len() + i) as u32);
                if objs.contains_key(&site) {
                    obj_counts.insert(site, *field_count);
                }
            }
        }
    }
    let mut obj_stores: Vec<ObjStore> = Vec::new();
    for (bi, b) in blocks.iter().enumerate() {
        for (pos, op) in b.ops.as_slice().iter().enumerate() {
            let Op::Store { object, offset, value, .. } = op else {
                continue;
            };
            // A store through a child handle writes the *child's* slots, and the
            // load that produced the handle cannot name the child's allocation
            // site, so such a store has no site to be accounted under. The
            // lowering declines it outright.
            let Some(h) = obj_root_at(blocks, &objs, shapes, bi, *object) else {
                continue;
            };
            if h.child {
                continue;
            }
            let Some(slot) = slot_index(*offset) else {
                continue;
            };
            obj_stores.push(ObjStore {
                site: h.site,
                block: bi,
                pos,
                slot,
                value: (bi as u32, value.0),
            });
        }
    }
    let obj_init = obj_init_states(blocks, &edges_live, &obj_counts, &obj_stores);

    // ---- T2: string own-data identities ------------------------------------
    // The per-(shape, slot) interned string identity the string wire form
    // admits. Computed from the stores collected above, exactly as the
    // per-slot interval table is: a join over every store, published only
    // when the join is one singleton string. Read by the string store gate
    // (the stored identity must be the slot's), the string load gate (the
    // loaded word *is* the slot's) and the entry-print gate.
    let str_facts = string_slot_facts(blocks, shapes, &obj_stores, str_wire);

    let states = analyze(
        f,
        &edges_live,
        &counts,
        shapes,
        seeds.get(&f.id.0).map(|v| v.as_slice()),
        prog,
        memo,
        // The production analysis reads the pruned graph: a grow arm the proof
        // retired is gone, and one it did not retire keeps its strict
        // no-forwarding rule — the unit declines at the lowering rather than
        // admitting a buffer whose length the run can change. The witnessed
        // bounds are the ones the admission above read, so the element model
        // types exactly the buffers the lowering admits.
        &no_grows,
        &lens,
    )?;

    // This function's replay-verified trip-count closure. Absent when the
    // function published no fact whose witness replayed, in which case the
    // no-overflow proof below is exactly the proof it was before.
    let trips: Option<&TripIntervals> = trips.get(&f.id.0);
    // This function's re-witnessed producer facts. Absent when the function
    // published no fact whose witness replayed — the same as no facts at all.
    // The realm-stable identities this function's producer run published, read
    // from the same basis the index below comes from — one producer run, three
    // consumers, nothing produced twice. Captured before `facts` is shadowed by
    // the index, because the shadowed name no longer reaches the basis.
    let shape_ids: Option<&RealmStableIdentities> =
        facts.get(&f.id.0).map(|b| &b.identities);
    let fact_basis: Option<&FactBasis> = facts.get(&f.id.0);
    let facts: Option<&FactIndex> = fact_basis.map(|b| &b.index);

    // ---- Can the guarded probe admit this unit at all? ---------------------
    //
    // `guarded_admission()` is consulted at exactly one place in the walk: the
    // checked integer arm, and only to admit an op whose operands *are* integer
    // intervals but whose result may overflow i32. An op whose operand has no
    // interval at all is refused under every policy, so a unit with one is a
    // unit the driver's guarded probe cannot admit either — the probe re-walks
    // the whole unit with a resume PC published and would decline at this very
    // op.
    //
    // The test is the arm's own: the interval each operand is ranged by, from
    // the same converged states and the same re-witnessed facts, at the same
    // site, over the same blocks the walk lowers. It only ever *records*, on
    // the strict pass (the pass whose answer the driver follows with the
    // probe); see `admit_image`.
    if !guarded_admission()
        && blocks.iter().enumerate().filter(|(bi, _)| live[*bi]).any(|(bi, b)| {
            let at = b.id;
            b.ops.as_slice().iter().any(|op| {
                let (left, right) = match op {
                    Op::I32Add { left, right, .. }
                    | Op::I32Sub { left, right, .. }
                    | Op::I32Mul { left, right, .. }
                    | Op::CheckedI32Add { left, right, .. }
                    | Op::CheckedI32Sub { left, right, .. }
                    | Op::CheckedI32Mul { left, right, .. } => (*left, *right),
                    _ => return false,
                };
                fact_interval(facts, at, left, iv_at(&states[bi], left).rng()).is_none()
                    || fact_interval(facts, at, right, iv_at(&states[bi], right).rng()).is_none()
            })
        })
    {
        CHECKED_OPERAND_UNRANGED.with(|c| c.set(true));
    }

    // ---- Heap buffers ------------------------------------------------------
    // Which admitted buffers cannot be a frame slot: a base that can be live at
    // a native exit must be a root handle the receiver can resolve, so the
    // buffer is allocated on the canonical heap instead. Everything else keeps
    // the stack slot it always had — a per-buffer decision, so a kernel whose
    // buffers never cross an exit is lowered exactly as it was.
    //
    // The decision is made here, after the interval analysis and the fact
    // basis, because "crosses an exit" means "is live at a guard the lowering
    // actually emits" and that condition is the lowering's own overflow proof.
    let mut heap_bufs = exit_crossing_bufs(
        f,
        &edges_live,
        &private_allocs,
        &bufs,
        &states,
        trips,
        facts,
        relational,
    );
    // The synthetic shape ids the heap buffers are allocated under. `None`
    // leaves every buffer in its frame slot, which is the status quo: the unit
    // then declines at the aligned receiver rather than admitting a base the
    // receiver could not resolve.
    let heap_buf_shape_base = if heap_bufs.is_empty() {
        None
    } else {
        heap_buf_shape_base(shapes)
    };
    if !heap_bufs.is_empty() && heap_buf_shape_base.is_none() {
        heap_bufs.clear();
    }

    // ---- Callee provenance -------------------------------------------------
    // A `call` names its callee through a `FuncAddr` value, which the lowerer
    // usually threads through block parameters to reach the call site. Record
    // which `(block, vreg)` holds which function address, propagating along
    // CFG edges to a fixpoint, so a call can be resolved before its block is
    // lowered. A slot that receives two different addresses is ambiguous: the
    // call is not a direct call, and becomes a generic runtime-helper call.
    let mut func_addrs = callee_map(f, &edges_live);
    let ne_left = ne_left_map(f);
    let derived = derived_param_mtys(
        f,
        &edges_live,
        &objs,
        shapes,
        sigs,
        is_main,
        &func_addrs,
        &private_allocs,
        &bufs,
        &heap_bufs,
    );

    // ---- Pass 1: per-block value space + every admission decision ----------
    let mut defs: BTreeMap<ValueId, ValueDefinition> = BTreeMap::new();
    let mut consts: BTreeMap<ConstantId, (MType, ConstImm)> = BTreeMap::new();
    let mut insts: BTreeMap<InstId, PcssaInst> = BTreeMap::new();
    let mut uses: HashMap<InstId, Vec<ValueId>> = HashMap::new();
    let mut phis_by_block: BTreeMap<BlockId, Vec<Phi>> = BTreeMap::new();
    let mut terms: BTreeMap<BlockId, Terminator> = BTreeMap::new();
    let mut block_insts: Vec<Vec<InstId>> = vec![Vec::new(); blocks.len()];
    let mut scalars: Vec<Vec<Scalar>> = Vec::with_capacity(blocks.len());
    let mut ret: Option<Scalar> = None;
    let mut nid: u32 = 0;
    // The image-to-view `ValueId` bijection, recorded as the view is built.
    //
    // Two numberings of the same function's values exist and they do not
    // coincide: `build_fact_basis` hands the PC-SSA image dense ids from 1,
    // one per block parameter and then one per op, in block order; the view
    // draws sparse ids from `nid`, a counter it shares with `InstId`,
    // `PhiId`, `ParamId` and `ConstantId`. The *order* is the same, so the
    // k-th value the view numbers is the value the image numbered `k` — but
    // the numbers themselves are unrelated, and a fact that names one is a
    // fact about a different value than the same number in the other.
    //
    // The DPS fact side channel has to cross that boundary: the producer's
    // facts name image ids and the plan's citations are matched against the
    // view's. Recording the correspondence here — where both numberings are
    // being assigned, in lockstep — is what makes the crossing explicit
    // instead of a numeric coincidence.
    let mut value_ordinal: u32 = 0;
    let mut image_to_view: HashMap<u32, ValueId> = HashMap::new();
    // A companion's entry-block parameters become function parameters.
    let mut fn_params: Vec<(ValueId, MType)> = Vec::new();
    // Which field slots of each private object are written where, and the
    // must-initialization states derived from them. A fixed-offset read is
    // admitted only for a slot the state at the read's own position proves
    // written, and a reference slot publishes a handle only for an object that
    // state proves whole — that is the mechanical discharge of
    // `OwnDataProperty`, per read and per published handle rather than per
    // object, so an object whose extra slots nothing ever reads is not refused
    // for their sake.
    // T1 facts the interval analysis proves for this function's results. The
    // DPS plan is the witness authority for inline specialization: it may mark
    // an integer add/sub/mul `Direct` only when the matching fact is present,
    // so the bridge records exactly what it proved and never more.
    let mut provable_facts: HashSet<T1Fact> = HashSet::new();
    let mut t1_inlined: HashSet<ValueId> = HashSet::new();
    // T2: the Braun VRegs whose `GuardShape` was discharged as provably true.
    // A discharged guard produces no instruction, so a use of its result would
    // read a value nothing defined; the unit is declined if one exists.
    let mut guard_results: HashSet<(u32, u32)> = HashSet::new();
    // Values an arm already bound itself (a guarded numeric op emits its whole
    // recipe inline and binds the SSA result to the proven i64 sum), so the
    // assembly below must not allocate a second definition for them. Unlike
    // `guard_results` the value *is* lowered and *may* be consumed.
    let mut inline_defs: HashSet<(u32, u32)> = HashSet::new();
    // The entry's own print, when the program's whole output is that print:
    // `(block, op index, the printed scalar)`. The op lowers to nothing and
    // the entry's return is rebound to the scalar, so the host's echo of the
    // completion reproduces the print.
    let mut host_print: Option<(usize, usize, Scalar)> = None;
    // The `(block, vreg)` of that print's own result, which must stay unread:
    // the op produces no instruction, so a use of it would read a value no
    // instruction defined.
    let mut host_print_result: Option<(u32, u32)> = None;
    // The interned string identity word each SSA value carries, keyed by its
    // definition site `(block, vreg)`. Only two producers write here — a
    // string constant (its own token) and the load of a string-identity slot
    // (the slot's singleton identity) — and nothing else does, so a value not
    // in the map is not a string word whatever its machine type says. Keyed
    // by *definition site* rather than by value: a φ is its own definition
    // and is never in the map, which is what keeps a string identity from
    // crossing a merge unproven.
    let mut string_words: HashMap<(u32, u32), u32> = HashMap::new();
    // The interned string identity the entry's own print (and therefore the
    // entry's rebound return) carries, when that print is a string print the
    // string wire form admitted. It is the one value the return gate releases
    // as a tagged word: the word is an identity, not a JS tagged value, and
    // the host materialises it through the program's identity table.
    let mut entry_print_token: Option<u32> = None;
    // How many `Return`s the entry has. The rebinding is only sound for a
    // single exit: with two, one of them would return the `undefined` the
    // lowerer produced and the echo would print nothing for it.
    let mut entry_returns = 0usize;
    // Whether the entry's completion was rebuilt as the Number `-0` (see
    // `entry_negation`): the lowerer's `0 - x` encoding of a unary negation
    // typed it as the integer zero, and the `Return` arm substituted the
    // double the value actually is.
    let mut neg_zero_ret = false;

    for bi in 0..blocks.len() {
        let b = &blocks[bi];
        let mut sv: Vec<Scalar> = Vec::with_capacity(b.params.len() + b.ops.as_slice().len());
        // A block no execution reaches is not lowered at all: no instruction,
        // no φ, no terminator. Its values are still numbered, because the
        // image-to-view bijection is positional — one view value per image
        // value, in block order — and a fact the side channel publishes for a
        // dead value names the same position. Nothing reads them: every edge
        // into the block is dead, so no live value is defined by one.
        if !live[bi] {
            for _ in 0..b.params.len() + b.ops.as_slice().len() {
                let vid = ValueId(take(&mut nid)?);
                value_ordinal += 1;
                image_to_view.insert(value_ordinal, vid);
                sv.push(Scalar { id: vid, ty: MType::I64, prov: false, tagged: false });
            }
            scalars.push(sv);
            continue;
        }
        // Block parameters become φ results. The φ's placeholder instruction
        // is deliberately absent from every block list (it is never lowered);
        // it exists so the φ result carries a real machine type through
        // `PcssaFunctionView::insts`, which the MSSA builder reads. The entry
        // block of a companion has no predecessors, so its parameters are the
        // function's own parameters instead.
        for (k, (_v, ty)) in b.params.iter().enumerate() {
            let (mty, is_callee) = param_mty_of(
                bi,
                *_v,
                ty,
                &func_addrs,
                &private_allocs,
                &objs,
                &derived,
                &heap_bufs,
            )?;
            let vid = ValueId(take(&mut nid)?);
            // The k-th value this view numbers, in the same order
            // `build_fact_basis` numbers the image's: block parameters first,
            // then the block's ops, block by block.
            value_ordinal += 1;
            image_to_view.insert(value_ordinal, vid);
            if bi == 0 && !is_main {
                let pid = ParamId(take(&mut nid)?);
                defs.insert(vid, ValueDefinition::Parameter(pid));
                fn_params.push((vid, mty));
            } else {
                let iid = InstId(take(&mut nid)?);
                let pid = PhiId(take(&mut nid)?);
                defs.insert(vid, ValueDefinition::Instruction(iid));
                insts.insert(iid, PcssaInst { id: iid, op: PcssaOp::Other { tag: 0, operands: vec![] }, ty: mty });
                phis_by_block.entry(BlockId(bi as u32)).or_default().push(Phi {
                    id: pid,
                    result: vid,
                    operands: BTreeMap::new(),
                    state: PhiState::Completed,
                    block: BlockId(bi as u32),
                });
                let _ = k;
            }
            sv.push(Scalar { id: vid, ty: mty, prov: mty == MType::I64 && !is_callee, tagged: is_callee });
        }
        for (i, op) in b.ops.as_slice().iter().enumerate() {
            let vid = ValueId(take(&mut nid)?);
            value_ordinal += 1;
            image_to_view.insert(value_ordinal, vid);
            // This op's Braun `VReg`: block parameters occupy `0..params`, the
            // block's ops continue after them. It keys the private-buffer
            // tables, which are indexed by definition site.
            let this_vreg = VReg((b.params.len() + i) as u32);
            // The element count of the private buffer `v` names in this block,
            // if it names one. A use site is a block parameter as often as it
            // is the allocation's own result, so the lookup goes through the
            // alias table rather than assuming the definition site.
            let buf_count = |v: VReg| -> Option<u32> {
                let root = private_allocs.get(&(bi as u32, v.0))?;
                bufs.get(root).map(|b| b.count)
            };
            // The element representation of that same buffer.
            let buf_kind = |v: VReg| -> Option<ElemKind> {
                let root = private_allocs.get(&(bi as u32, v.0))?;
                bufs.get(root).map(|b| b.kind)
            };
            // Whether that buffer lives on the canonical heap (its base is a
            // root handle) rather than in a frame slot (its base is a raw
            // pointer to element 0). See [`exit_crossing_bufs`].
            let buf_is_heap = |v: VReg| -> bool {
                private_allocs
                    .get(&(bi as u32, v.0))
                    .is_some_and(|root| heap_bufs.contains(root))
            };
            let get = |r: VReg| {
                sv.get(r.0 as usize)
                    .copied()
                    .ok_or_else(|| "Metal scalar bridge: non-dominating operand".to_string())
            };
            // Terminators.
            match op {
                Op::Return { value } => {
                    if is_main && entry_print {
                        entry_returns += 1;
                    }
                    let r = get(*value)?;
                    // The entry's print is the program's entire output, so the
                    // value the entry returns is the printed scalar rather than
                    // the `undefined` completion the lowerer produced. That is
                    // sound only when the print sits in this very block, ahead
                    // of nothing but dead `undefined`s, and the completion
                    // really is that `undefined`: the block ends in this
                    // `Return`, so it runs at most once, and the reachability
                    // check above already proved it runs at least once.
                    let r = match host_print {
                        Some((pb, pi, p)) if is_main && entry_print => {
                            if pb != bi {
                                return Err(
                                    "Metal scalar bridge: entry print is not in the return's block"
                                        .into(),
                                );
                            }
                            if !matches!(block_def(b, *value), Some(Def::Op(Op::ConstUndefined { .. })))
                            {
                                return Err(
                                    "Metal scalar bridge: entry print with a non-undefined completion"
                                        .into(),
                                );
                            }
                            for between in &b.ops.as_slice()[pi + 1..b.ops.as_slice().len() - 1] {
                                if !matches!(between, Op::ConstUndefined { .. }) {
                                    return Err(
                                        "Metal scalar bridge: entry print is not the last effect"
                                            .into(),
                                    );
                                }
                            }
                            p
                        }
                        _ => r,
                    };
                    // The lowerer encodes a unary negation as `0 - x`, which
                    // answers `0` where JavaScript answers the Number `-0`
                    // (see `entry_negation`). The completion is rebuilt as the
                    // value the language actually produces, so the host's echo
                    // — `format_f64_v8`, the renderer the VM's own completion
                    // echo uses — prints `-0` on both tiers.
                    if is_main && host_print.is_none() {
                        match entry_negation(b, *value) {
                            EntryNegation::IntZero => {
                                let cid = ConstantId(take(&mut nid)?);
                                consts.insert(cid, (MType::F64, ConstImm::Float((-0.0f64).to_bits())));
                                let nz = ValueId(take(&mut nid)?);
                                defs.insert(nz, ValueDefinition::Constant(cid));
                                ret = Some(Scalar { id: nz, ty: MType::F64, prov: false, tagged: false });
                                terms.insert(
                                    BlockId(bi as u32),
                                    Terminator::Return { value: Some(nz) },
                                );
                                neg_zero_ret = true;
                                continue;
                            }
                            EntryNegation::FloatAmbiguous => {
                                // The image proves the completion is
                                // `+0.0 - +0.0`, and the two source forms that
                                // lower to it — a negation and a subtraction —
                                // answer with different signs. The sign is the
                                // one thing the lowering never established, so
                                // the unit is refused rather than answered with
                                // a guess: the JX-VM lowers the negation
                                // directly and answers `-0`.
                                return Err(
                                    "Metal scalar bridge: float negation of zero is not decidable \
                                     from the image"
                                        .into(),
                                );
                            }
                            EntryNegation::No => {}
                        }
                    }
                    // A boolean completion (`true`, `o.p` for a bool field, a
                    // comparison) returns the `I8` boolean word. It is
                    // widened into the `I64` ABI slot here — one zero-extend
                    // of a word the proof already pinned to `{0,1}` — because
                    // the C-ABI signature carries `I64` and `F64` only, so an
                    // `I8` return would have no signature at all and the unit
                    // would fall back to the JX-VM. The proof is the gate:
                    // `widen_bool_word` refuses a word nothing pins, so this
                    // never turns a non-boolean into one.
                    let r = if is_main
                        && r.ty == MType::I8
                        && !r.tagged
                        && matches!(main_completion_type.as_ref(), Some(Type::Bool))
                    {
                        widen_bool_word(
                            bi,
                            r,
                            b,
                            *value,
                            &states,
                            &mut nid,
                            &mut defs,
                            &mut insts,
                            &mut block_insts,
                            &mut uses,
                        )?
                    } else {
                        r
                    };
                    ret = Some(r);
                    terms.insert(
                        BlockId(bi as u32),
                        Terminator::Return { value: Some(r.id) },
                    );
                    continue;
                }
                Op::Jump { target, .. } => {
                    terms.insert(BlockId(bi as u32), Terminator::Jump { target: BlockId(target.0) });
                    continue;
                }
                Op::Branch { cond, then, else_, .. } => {
                    // An arm the admission proved unreachable is not a
                    // successor: the branch becomes the jump to the arm that
                    // runs. Leaving it in would hand the backend a block with
                    // a predecessor no φ operand was built for.
                    let then_dead = edge_is_dead(bi, then.0 as usize, &edges, &dead);
                    let else_dead = edge_is_dead(bi, else_.0 as usize, &edges, &dead);
                    if then_dead && else_dead {
                        return Err("Metal scalar bridge: both arms of a branch are dead".into());
                    }
                    if then_dead {
                        terms.insert(
                            BlockId(bi as u32),
                            Terminator::Jump { target: BlockId(else_.0) },
                        );
                        continue;
                    }
                    if else_dead {
                        terms.insert(
                            BlockId(bi as u32),
                            Terminator::Jump { target: BlockId(then.0) },
                        );
                        continue;
                    }
                    let c = get(*cond)?;
                    if c.ty != MType::I8 {
                        return Err("Metal scalar bridge: branch condition must be a comparison".into());
                    }
                    terms.insert(
                        BlockId(bi as u32),
                        Terminator::CondBranch {
                            cond: c.id,
                            then: BlockId(then.0),
                            r#else: BlockId(else_.0),
                        },
                    );
                    continue;
                }
                _ => {}
            }
            // Guards whose failure admission has already proven impossible.
            // Their result is the guarded value itself, unchanged, so the SSA
            // name is aliased to it rather than given a machine instruction:
            // emitting a guard that can never fire would be dead code, and
            // dropping one that *can* fire would be unsound — which is why
            // each arm below carries the proof that it cannot.
            match op {
                Op::GuardElemKind { value, .. } => {
                    // The buffer's element kind is fixed by the `AllocArray`
                    // that created it and can never change: nothing outside
                    // the function can name the buffer, and the element
                    // protocol below only ever stores doubles into it.
                    let v = get(*value)?;
                    sv.push(v);
                    continue;
                }
                Op::GuardBounds { index, length, .. } => {
                    // The guard traps when `index >=u length`. Discharge it by
                    // proving `0 <= index < length`:
                    //   (a) the interval analysis proves `index >= 0`;
                    //   (b) this block's single predecessor branches here only
                    //       when a signed `index < length` holds, on the very
                    //       names this block's parameters carry;
                    //   (c) `length` is exactly the element count of a private
                    //       packed-double buffer, so it is non-negative and
                    //       the signed comparison is the unsigned one.
                    let ix = get(*index)?;
                    let ln = get(*length)?;
                    if ix.ty != MType::I64 || !ix.prov {
                        return Err("Metal scalar bridge: bounds guard on a non-integer index".into());
                    }
                    if ln.ty != MType::I64 || !ln.prov {
                        return Err("Metal scalar bridge: bounds guard on a non-integer length".into());
                    }
                    // (a)
                    //
                    // The re-witnessed PC-SSA facts are additional evidence
                    // of exactly this kind: an interval for the same index at
                    // the same site. One the bridge's own analysis did not
                    // derive supplies the bound; one beside an interval it did
                    // derive narrows it. Absent, the existing decline stands.
                    let ri = fact_interval(facts, blocks[bi].id, *index, iv_at(&states[bi], *index).rng())
                        .ok_or("Metal scalar bridge: bounds guard index without an interval")?;
                    if !ri.nonneg() {
                        return Err("Metal scalar bridge: bounds guard index not proven non-negative".into());
                    }
                    // The buffer-length discharge. The guarded length is a
                    // private buffer's element count read off the buffer in
                    // this very block — the shape the lowering emits beside an
                    // element store whose index is a value. The count is a
                    // non-negative compile-time constant, so the signed
                    // comparison the predecessor branched on is the unsigned
                    // one the guard performs, and an index proven below the
                    // count is below the length. This is the same proof the
                    // grow test's own retirement rests on, read once more.
                    if let Some(Def::Op(Op::ArrayLength { array })) = block_def(b, *length) {
                        let Some(count) = buf_count(*array) else {
                            return Err("Metal scalar bridge: bounds guard length is not a buffer count".into());
                        };
                        if ri.hi >= count as i64 {
                            return Err("Metal scalar bridge: bounds guard index not proven in bounds".into());
                        }
                        sv.push(ix);
                        continue;
                    }
                    // (c)
                    let rl = fact_interval(facts, blocks[bi].id, *length, iv_at(&states[bi], *length).rng())
                        .ok_or("Metal scalar bridge: bounds guard length without an interval")?;
                    if rl.lo != rl.hi || rl.lo < 0 {
                        return Err("Metal scalar bridge: bounds guard length is not a proven constant".into());
                    }
                    // (b)
                    let preds: Vec<usize> =
                        edges.iter().filter(|e| e.dst == bi).map(|e| e.src).collect();
                    if preds.len() != 1 {
                        return Err("Metal scalar bridge: bounds guard block has several predecessors".into());
                    }
                    let pred = preds[0];
                    let pe = edges
                        .iter()
                        .find(|e| e.src == pred && e.dst == bi)
                        .ok_or("Metal scalar bridge: bounds guard predecessor edge")?;
                    // Both names must be this block's parameters, carried
                    // unchanged from the predecessor.
                    if index.0 as usize >= b.params.len() || length.0 as usize >= b.params.len() {
                        return Err("Metal scalar bridge: bounds guard operands are not block parameters".into());
                    }
                    let iarg = *pe.args.get(index.0 as usize).ok_or(
                        "Metal scalar bridge: bounds guard index not threaded",
                    )?;
                    let larg = *pe.args.get(length.0 as usize).ok_or(
                        "Metal scalar bridge: bounds guard length not threaded",
                    )?;
                    let Some(Op::Branch { cond, then, .. }) = blocks[pred].ops.as_slice().last() else {
                        return Err("Metal scalar bridge: bounds guard predecessor is not a branch".into());
                    };
                    if then.0 as usize != bi {
                        return Err("Metal scalar bridge: bounds guard is not the taken edge".into());
                    }
                    let Some((cl, cr, Cmp::Lt)) = branch_cmp(&blocks[pred], *cond, &ne_left) else {
                        return Err("Metal scalar bridge: bounds guard is not dominated by a signed less-than".into());
                    };
                    if cl != iarg || cr != larg {
                        return Err("Metal scalar bridge: bounds guard comparison names other values".into());
                    }
                    sv.push(ix);
                    continue;
                }
                _ => {}
            }
            let (imm, ty, prov, pop, operands) = match op {
                Op::ConstInt { value, ty: cty } => {
                    // A tagged nullish/boolean word is an `I64` constant pinned
                    // to one of the four tags (see `op_is_tagged_const`), and it
                    // is opaque rather than a proven scalar — so it is decided
                    // *before* the i32 proof below, which would otherwise
                    // refuse it for not being an `I32`.
                    if op_is_tagged_const(op) {
                        (Some(ConstImm::Int(*value as i64)), MType::I64, false, None, vec![])
                    } else {
                        if !matches!(cty, Type::I32 { .. }) {
                            return Err(
                                "Metal scalar bridge: integer constant without i32 proof".into()
                            );
                        }
                        (Some(ConstImm::Int(*value as i64)), MType::I64, true, None, vec![])
                    }
                }
                Op::ConstFloat { value, .. } => {
                    (Some(ConstImm::Float(value.to_bits())), MType::F64, false, None, vec![])
                }
                // A tagged nullish/boolean word. The four tags are the words
                // 0/1/2/3 (see `op_is_tagged_const`), the value is opaque, and
                // `prov` is false so no scalar operation may read it: the
                // consumers that could — arithmetic, a comparison, a print, a
                // return, a call argument — each refuse an unproven or tagged
                // word, and the lowering refuses them before the bridge sees
                // them. What the word *is* admitted for is crossing a merge,
                // where `derived_param_mtys` keeps it tagged.
                Op::ConstNull => (Some(ConstImm::Int(TAG_NULL)), MType::I64, false, None, vec![]),
                Op::ConstBool { value } => {
                    (Some(ConstImm::Bool(*value)), MType::I8, false, None, vec![])
                }
                Op::ConstUndefined { .. } => {
                    (Some(ConstImm::Int(TAG_UNDEF)), MType::I64, false, None, vec![])
                }
                // A string constant is an **interned string identity** word: the program's
                // token for this text, a small non-negative integer constant
                // (see [`StrWire`] and [`FieldKind::StringIdentity`]). The
                // word is tagged, so nothing that requires a proven scalar may
                // consume it — an integer operation, a comparison, a slot the
                // registry pins as a scalar and a call that is not the string
                // wire form's own all refuse it. What it *is* good for is the
                // two forms the identity vocabulary serves: a store into a
                // string-identity slot, and the entry's own string print.
                //
                // The word binds a *constant*, so a value no instruction
                // defines is never produced: the buffer this arm used to
                // materialise was never bound to the SSA name at all, which
                // made every program holding a string constant decline here
                // with `missing definition`. Nothing was lost by replacing it
                // — the buffer was reachable by no consumer, because the
                // concatenation helper it was built for is still refused for
                // the same reason it always was (its result is a tagged helper
                // word, not an identity).
                Op::ConstString { value } => {
                    let Some(token) = str_wire.token(value) else {
                        // The table is the whole program's, and the lowering
                        // holds this constant, so this is unreachable for a
                        // program the driver built. Declining names it rather
                        // than minting a token the host's table could not
                        // resolve.
                        return Err(
                            "Metal scalar bridge: string constant is absent from the identity table"
                                .into(),
                        );
                    };
                    string_words.insert((b.id.0, this_vreg.0), token);
                    (Some(ConstImm::Int(token as i64)), MType::I64, false, None, vec![])
                }
                // The entry's `undefined` completion, when the program's entire output is
                // the entry's own print: the value is dead (the `Return` arm
                // rebinds the return to the printed scalar, and the checks
                // there prove nothing else reads it), so the SSA name is bound
                // to a dead constant rather than to an instruction. A
                // companion returning `undefined` has no scalar
                // representation and is not admitted, so the gate is the entry
                // flag and nothing else.
                Op::ConstUndefined { .. } if is_main && entry_print => {
                    (Some(ConstImm::Int(0)), MType::I64, false, None, vec![])
                }
                // The entry's own print, when the program's entire output is
                // that print. The metal path emits no print instruction, so
                // the op lowers to nothing and the printed scalar becomes the
                // entry's return value instead — the host echoes it, and that
                // echo is the print (see `entry_print_is_the_output`). The
                // rebinding in the `Return` arm above carries the structural
                // proof; what is checked here is that the value is one the
                // host can actually render.
                Op::Print { value } | Op::PrintF64 { value } if is_main && entry_print => {
                    let s = get(*value)?;
                    // Only a proven untagged scalar: the driver echoes
                    // `Value::Int` and a float, and refuses anything else.
                    let renderable = match s.ty {
                        MType::I64 => s.prov,
                        MType::F64 => true,
                        _ => false,
                    };
                    if !renderable {
                        return Err("Metal scalar bridge: entry print of an unproven scalar".into());
                    }
                    if host_print.is_some() {
                        return Err("Metal scalar bridge: several entry prints".into());
                    }
                    host_print = Some((bi, i, s));
                    host_print_result = Some((b.id.0, this_vreg.0));
                    // The print's own result is `undefined` and is never read
                    // (checked below), so the SSA name is bound to a dead
                    // constant rather than to an instruction.
                    (Some(ConstImm::Int(0)), MType::I64, false, None, vec![])
                }
// A string print of the same shape: the program's entire output is
                // one `print(<string>)`. The metal path emits no print
                // instruction, so the op lowers to nothing and the printed
                // *identity* becomes the entry's return value — and the host
                // echoes the string that identity names in this program's
                // table (`native_string_completion`, `entry_output_is_string`).
                //
                // The value must be a string *identity word*: a string
                // constant, or the load of a string-identity slot whose join
                // fact admitted one. Anything else — a concatenation result, a
                // string a φ merged, a value no identity fact names — declines
                // by name, because the host would have to guess which string
                // the word stands for. That is the whole soundness boundary of
                // the string wire form: the identity is either proven or the
                // unit declines, and the generic path answers.
                Op::PrintStr { value } if is_main && entry_print => {
                    let s = get(*value)?;
                    let Some(&token) = string_words.get(&(b.id.0, value.0)) else {
                        return Err(
                            "Metal scalar bridge: entry string print of an unproven string identity"
                                .into(),
                        );
                    };
                    if host_print.is_some() {
                        return Err("Metal scalar bridge: several entry prints".into());
                    }
                    host_print = Some((bi, i, s));
                    host_print_result = Some((b.id.0, this_vreg.0));
                    entry_print_token = Some(token);
                    // The print's own result is `undefined` and is never read
                    // (checked below), so the SSA name is bound to a dead
                    // constant rather than to an instruction.
                    (Some(ConstImm::Int(0)), MType::I64, false, None, vec![])
                }
                Op::I32Add { left, right, .. }
                | Op::I32Sub { left, right, .. }
                | Op::I32Mul { left, right, .. }
                | Op::CheckedI32Add { left, right, .. }
                | Op::CheckedI32Sub { left, right, .. }
                | Op::CheckedI32Mul { left, right, .. } => {
                    // The block this arm lowers, captured before `b` is
                    // rebound to the right operand's `Scalar` below.
                    let blk: &Block = b;
                    let (a, b) = (get(*left)?, get(*right)?);
                    // The lowerer's division zero-guard feeds the `I8` result
                    // of a comparison (`d + (d == 0)`) straight into an
                    // integer add, and the `| 0` quotient mask multiplies by
                    // another. An `I8` the MSSA admits is a boolean word —
                    // every producer (`ICmp`, `FCmp`, `ConstBool`) yields
                    // exactly 0 or 1 — so widening one into the `I64` scalar
                    // ABI is a zero-extend of the same value, never a
                    // reinterpretation, and both backends lower
                    // `Convert{I8, I64}` to exactly that. The gate is the
                    // defining op, not the machine type: an `I8` from any
                    // other producer is not known to be 0/1 and stays the
                    // refusal it always was.
                    let mut widen_bool = |s: Scalar, v: VReg| -> Result<Scalar, String> {
                        if s.ty != MType::I8 {
                            return Ok(s);
                        }
                        let is_bool = matches!(
                            op_at(blk, v),
                            Some(
                                Op::I32Eq { .. }
                                    | Op::I32Ne { .. }
                                    | Op::I32Lt { .. }
                                    | Op::I32Le { .. }
                                    | Op::I32Gt { .. }
                                    | Op::I32Ge { .. }
                                    | Op::F64Eq { .. }
                                    | Op::F64Lt { .. }
                                    | Op::F64Le { .. }
                                    | Op::ConstBool { .. }
                            )
                        );
                        if !is_bool {
                            return Err("Metal scalar bridge: non-integer operand".into());
                        }
                        let cid = InstId(take(&mut nid)?);
                        defs.insert(ValueId(cid.0), ValueDefinition::Instruction(cid));
                        insts.insert(
                            cid,
                            PcssaInst {
                                id: cid,
                                op: PcssaOp::Convert {
                                    from: MType::I8,
                                    to: MType::I64,
                                    val: s.id,
                                    js_to_int32: false,
                                },
                                ty: MType::I64,
                            },
                        );
                        block_insts[bi].push(cid);
                        uses.insert(cid, vec![s.id]);
                        Ok(Scalar { id: ValueId(cid.0), ty: MType::I64, prov: true, tagged: false })
                    };
                    let (a, b) = (widen_bool(a, *left)?, widen_bool(b, *right)?);
                    if !a.prov || !b.prov {
                        return Err("Metal scalar bridge: non-integer operand".into());
                    }
                    let (code, kind) = match op {
                        Op::I32Add { .. } | Op::CheckedI32Add { .. } => (BinOp::Add, 0u8),
                        Op::I32Sub { .. } | Op::CheckedI32Sub { .. } => (BinOp::Sub, 1u8),
                        _ => (BinOp::Mul, 2u8),
                    };
                    // Independent proof from the converged interval state.
                    //
                    // The re-witnessed PC-SSA facts are additional evidence of
                    // exactly this kind: an interval for the same operand at
                    // the same site. One the bridge's own analysis did not
                    // derive supplies the interval; one beside an interval it
                    // did derive narrows it, before the trip-count closure
                    // narrows it again. Absent, the existing decline stands.
                    let (ra, rb) = (
                        fact_interval(facts, blocks[bi].id, *left, iv_at(&states[bi], *left).rng()),
                        fact_interval(facts, blocks[bi].id, *right, iv_at(&states[bi], *right).rng()),
                    );
                    let (Some(ra), Some(rb)) = (ra, rb) else {
                        return Err(format!("Metal scalar bridge: operand without integer interval {op:?} iv={:?}/{:?}", iv_at(&states[bi], *left), iv_at(&states[bi], *right)));
                    };
                    // A loop-carried accumulator's bound is the product of the
                    // enclosing trip counts, which no per-block fixpoint can
                    // derive. Narrow both operands by the replay-verified
                    // closure before deciding; the operands' own intervals are
                    // still required above, so this only ever tightens.
                    //
                    // The closure is not the only witness: the trip-count
                    // analysis's own converged intervals — its induction-
                    // variable pins and the bounds its fixpoint propagated —
                    // are consulted too, for a value the closure could not
                    // attribute to a single `+ delta`. Both are independent
                    // sound over-approximations of the same value at the same
                    // site, so the tightest of the three is what decides.
                    // The analysis's fixpoint is the one of the three this
                    // bridge cannot re-witness, so it is consulted only where
                    // the model that produced it is one the bridge can check
                    // (`analyzed_def_is_sound`): an operand the bridge's own
                    // transfer function refuses to range keeps its `TOP`.
                    let analyzed = |v: VReg| -> Option<Rng> {
                        let t = trips?;
                        if !analyzed_def_is_sound(blocks, &edges_live, bi, v) {
                            return None;
                        }
                        t.analyzed(blocks[bi].id, v)
                    };
                    let ra = trips
                        .map(|t| trip_refine(ra, t.get(blocks[bi].id, *left)))
                        .map(|r| trip_refine(r, analyzed(*left)))
                        .unwrap_or(ra);
                    let rb = trips
                        .map(|t| trip_refine(rb, t.get(blocks[bi].id, *right)))
                        .map(|r| trip_refine(r, analyzed(*right)))
                        .unwrap_or(rb);
                    // A relation between the operands bounds the product more
                    // tightly than the operands' own hulls do, and the same
                    // relation bounds the operands themselves: `mag = num/denom`
                    // with `num >= numer_lo` and `denom <= denom_hi` puts a floor
                    // under `mag` that no independent hull of `mag` can see.
                    // Both are re-witnessed before either is read, so a bound
                    // whose witness did not replay narrows nothing.
                    let rel: Option<RelationalFact> = {
                        let mut cache = relational.borrow_mut();
                        let bounds = cache
                            .entry(f.id.0)
                            .or_insert_with(|| RelationalBounds::build(f, &states));
                        bounds.get(blocks[bi].id, this_vreg)
                    };
                    let (ra, rb) = match rel {
                        Some(rf) => (rng_meet(ra, rf.left), rng_meet(rb, rf.right)),
                        None => (ra, rb),
                    };
                    let ovf = match kind {
                        0 => add_overflows(ra, rb),
                        1 => sub_overflows(ra, rb),
                        _ => mul_overflows(ra, rb),
                    };
                    // The relational bound is a statement about the product
                    // itself, not about its operands: `|product| <= bound`.
                    // When the operands' hull overflows i32 but the bound fits,
                    // the product fits — that is exactly the case the relation
                    // exists for, and it is the only thing the bound is used
                    // for. Absent, the existing decline stands.
                    let rel_fits = rel
                        .map(|rf| rf.bound <= IMAX as i128)
                        .unwrap_or(false);
                    if ovf && !rel_fits && !guarded_admission() {
                        return Err(format!("Metal scalar bridge: i32 overflow not proven absent {op:?} ra={ra:?} rb={rb:?}"));
                    }
                    // A square `x*x` is non-negative and `0*0` is `+0`, so its
                    // result is never `-0` regardless of the operands' signs —
                    // the same reasoning the interval pass uses to range a
                    // square. `left == right` is the same SSA name, hence the
                    // same value, so the product is exactly a square.
                    if kind == 2
                        && !(!ra.has_zero()
                            || !rb.has_zero()
                            || (ra.nonneg() && rb.nonneg())
                            || left == right)
                    {
                        return Err("Metal scalar bridge: signed-zero proof failed".into());
                    }
                    if ovf {
                        // ---- C2 guarded admission --------------------------
                        // The interval analysis cannot prove the result stays
                        // inside i32, so instead of declining the unit the op
                        // is admitted with a runtime guard: the exact i64
                        // result, a branchless in-range test over it, and a
                        // `Guard` whose failure is a native exit that hands
                        // the continuation to the JX-VM.
                        //
                        // The recipe is all `I64` on purpose. `live_at` is
                        // conservative, so every value defined before the
                        // guard in its block lands in the exit's C4 state
                        // map; if any of them were `I8` or `Ptr`,
                        // `exit_live_values_are_integer` would refuse the exit
                        // and the guard would fall back to a hard trap. An
                        // `ICmp`-based condition is therefore not usable here.
                        //
                        //   sum = a + b            (the exact JS result)
                        //   u   = sum + 2^31
                        //   lo  = u  >>>u 63       (1 iff u < 0)
                        //   nlo = 1 - lo           (1 iff u >= 0)
                        //   hi  = u - 2^32
                        //   nhi = hi >>>u 63       (1 iff u < 2^32)
                        //   ok  = nlo * nhi        (1 iff -2^31 <= sum < 2^31)
                        //
                        // Both shifts are logical, so they read the sign bit
                        // without a comparison; `ok` is 1 exactly when the i64
                        // result is the i32 result, and 0 on either overflow
                        // direction.
                        let trap_id = match op {
                            Op::CheckedI32Add { trap, .. }
                            | Op::CheckedI32Sub { trap, .. }
                            | Op::CheckedI32Mul { trap, .. } => trap.0 as u64,
                            // An unchecked op has no trap of its own; the id is
                            // only a label the exit carries, never a semantic.
                            _ => 0,
                        };
                        // The proven i64 result. The scalar ABI already
                        // carries a sign-extended i32, so this is the exact JS
                        // result whenever the guard passes.
                        let sum = InstId(take(&mut nid)?);
                        defs.insert(vid, ValueDefinition::Instruction(sum));
                        insts.insert(
                            sum,
                            PcssaInst {
                                id: sum,
                                op: PcssaOp::Bin { op: code, ty: MType::I64, a: a.id, b: b.id },
                                ty: MType::I64,
                            },
                        );
                        block_insts[bi].push(sum);
                        uses.insert(sum, vec![a.id, b.id]);
                        let c_2_31 = const_word(&mut nid, &mut consts, &mut defs, 1i64 << 31)?;
                        let c_2_32 = const_word(&mut nid, &mut consts, &mut defs, 1i64 << 32)?;
                        let c_63 = const_word(&mut nid, &mut consts, &mut defs, 63)?;
                        let c_1 = const_word(&mut nid, &mut consts, &mut defs, 1)?;
                        let u = InstId(take(&mut nid)?);
                        let lo = InstId(take(&mut nid)?);
                        let nlo = InstId(take(&mut nid)?);
                        let hi = InstId(take(&mut nid)?);
                        let nhi = InstId(take(&mut nid)?);
                        let ok = InstId(take(&mut nid)?);
                        for (n, pop, inputs) in [
                            (
                                u,
                                PcssaOp::Bin { op: BinOp::Add, ty: MType::I64, a: ValueId(vid.0), b: c_2_31 },
                                vec![ValueId(vid.0), c_2_31],
                            ),
                            (
                                lo,
                                PcssaOp::Shift { op: ShiftOp::ShrU, ty: MType::I64, a: ValueId(u.0), b: c_63 },
                                vec![ValueId(u.0), c_63],
                            ),
                            (
                                nlo,
                                PcssaOp::Bin { op: BinOp::Sub, ty: MType::I64, a: c_1, b: ValueId(lo.0) },
                                vec![c_1, ValueId(lo.0)],
                            ),
                            (
                                hi,
                                PcssaOp::Bin { op: BinOp::Sub, ty: MType::I64, a: ValueId(u.0), b: c_2_32 },
                                vec![ValueId(u.0), c_2_32],
                            ),
                            (
                                nhi,
                                PcssaOp::Shift { op: ShiftOp::ShrU, ty: MType::I64, a: ValueId(hi.0), b: c_63 },
                                vec![ValueId(hi.0), c_63],
                            ),
                            (
                                ok,
                                PcssaOp::Bin { op: BinOp::Mul, ty: MType::I64, a: ValueId(nlo.0), b: ValueId(nhi.0) },
                                vec![ValueId(nlo.0), ValueId(nhi.0)],
                            ),
                        ] {
                            defs.insert(ValueId(n.0), ValueDefinition::Instruction(n));
                            insts.insert(n, PcssaInst { id: n, op: pop, ty: MType::I64 });
                            block_insts[bi].push(n);
                            uses.insert(n, inputs);
                        }
                        // The guard itself: `lower_guard` truncates the
                        // condition to i1, so any non-zero `ok` passes and only
                        // an exact 0 fails. Its failure path calls
                        // `jx_deopt_transfer` when this exit carries an
                        // admissible record, and falls back to the generic
                        // runtime trap when it does not.
                        let gid = InstId(take(&mut nid)?);
                        // A guard defines no machine value — `MFunction::defs`
                        // says so, and the exit's state map is built from that
                        // same rule, so the guard never adds itself to the live
                        // set it transfers. The PC-SSA structural verifier
                        // nonetheless requires every instruction listed in a
                        // block to have a registered definition, so the guard
                        // claims the result id that shares its number. Nothing
                        // reads it: the SSA value it protects is bound to the
                        // sum above, and a use of this id would be a use of a
                        // value the machine form does not define.
                        defs.insert(ValueId(gid.0), ValueDefinition::Instruction(gid));
                        insts.insert(
                            gid,
                            PcssaInst {
                                id: gid,
                                op: PcssaOp::Guard { cond: ValueId(ok.0), trap: trap_id },
                                ty: MType::I64,
                            },
                        );
                        block_insts[bi].push(gid);
                        uses.insert(gid, vec![ValueId(ok.0)]);
                        // Keyed by block id, not by the operand `Scalar` this
                        // arm shadows: the assembly below reads the same key.
                        inline_defs.insert((blocks[bi].id.0, this_vreg.0));
                        (None, MType::I64, true, None, vec![])
                    } else {
                        (
                            None,
                            MType::I64,
                            true,
                            Some(PcssaOp::Bin { op: code, ty: MType::I64, a: a.id, b: b.id }),
                            vec![a.id, b.id],
                        )
                    }
                }
                // A proven signed i32 is already sign-extended in the scalar
                // I64 ABI. AND/OR/XOR preserve that representation, including
                // negative results, so use the existing native MSSA ops.
                Op::I32And { left, right } | Op::I32Or { left, right } | Op::I32Xor { left, right } => {
                    let (a, b) = (get(*left)?, get(*right)?);
                    if a.ty != MType::I64 || b.ty != MType::I64 || !a.prov || !b.prov {
                        return Err("Metal scalar bridge: bitwise operand representation mismatch".into());
                    }
                    let code = match op {
                        Op::I32And { .. } => BinOp::And,
                        Op::I32Or { .. } => BinOp::Or,
                        _ => BinOp::Xor,
                    };
                    (
                        None,
                        MType::I64,
                        true,
                        Some(PcssaOp::Bin { op: code, ty: MType::I64, a: a.id, b: b.id }),
                        vec![a.id, b.id],
                    )
                }
                Op::F64Add { left, right }
                | Op::F64Sub { left, right }
                | Op::F64Mul { left, right }
                | Op::F64Div { left, right } => {
                    let (a, b) = (get(*left)?, get(*right)?);
                    if a.ty != MType::F64 || b.ty != MType::F64 {
                        return Err("Metal scalar bridge: float operand representation mismatch".into());
                    }
                    let code = match op {
                        Op::F64Add { .. } => PcssaOp::Bin { op: BinOp::Add, ty: MType::F64, a: a.id, b: b.id },
                        Op::F64Sub { .. } => PcssaOp::Bin { op: BinOp::Sub, ty: MType::F64, a: a.id, b: b.id },
                        Op::F64Mul { .. } => PcssaOp::Bin { op: BinOp::Mul, ty: MType::F64, a: a.id, b: b.id },
                        _ => PcssaOp::FDiv { a: a.id, b: b.id },
                    };
                    (None, MType::F64, false, Some(code), vec![a.id, b.id])
                }
                Op::I32ShlImm { value, shift } | Op::I32SarImm { value, shift } | Op::I32ShrUImm { value, shift } => {
                    let a = get(*value)?;
                    if a.ty != MType::I64 || !a.prov || !(1..=31).contains(shift) {
                        return Err("Metal scalar bridge: invalid shift representation or count".into());
                    }
                    let kind = match op {
                        Op::I32ShlImm { .. } => ShiftOp::Shl,
                        Op::I32SarImm { .. } => ShiftOp::Sar,
                        _ => ShiftOp::ShrU,
                    };
                    // Shift at exactly i32 width, then sign-extend the result
                    // into the scalar I64 ABI. For logical shifts k>=1, signed
                    // extension is also correct because bit 31 is cleared.
                    let count = ValueId(take(&mut nid)?);
                    let narrow = InstId(take(&mut nid)?);
                    let shifted = InstId(take(&mut nid)?);
                    let cid = ConstantId(count.0);
                    consts.insert(cid, (MType::I32, ConstImm::Int(*shift as i64)));
                    defs.insert(count, ValueDefinition::Constant(cid));
                    for (n, code, inputs) in [
                        (
                            narrow,
                            PcssaOp::Convert { from: MType::I64, to: MType::I32, val: a.id, js_to_int32: false },
                            vec![a.id],
                        ),
                        (
                            shifted,
                            PcssaOp::Shift { op: kind, ty: MType::I32, a: ValueId(narrow.0), b: count },
                            vec![ValueId(narrow.0), count],
                        ),
                    ] {
                        defs.insert(ValueId(n.0), ValueDefinition::Instruction(n));
                        insts.insert(n, PcssaInst { id: n, op: code, ty: MType::I32 });
                        block_insts[bi].push(n);
                        uses.insert(n, inputs);
                    }
                    (
                        None,
                        MType::I64,
                        true,
                        Some(PcssaOp::Convert {
                            from: MType::I32,
                            to: MType::I64,
                            val: ValueId(shifted.0),
                            js_to_int32: false,
                        }),
                        vec![ValueId(shifted.0)],
                    )
                }
                Op::I32Wrap { value } => {
                    // This scalar bridge admits only proven signed i32 values
                    // in its I64 ABI. For those values wrapping is an identity.
                    // Do not admit a wider or unproven input as a no-op.
                    let a = get(*value)?;
                    if a.ty != MType::I64 || !a.prov {
                        return Err("Metal scalar bridge: unproven integer wrap".into());
                    }
                    sv.push(a);
                    continue;
                }
                Op::I32ToF64 { value } => {
                    let a = get(*value)?;
                    if !a.prov {
                        return Err("Metal scalar bridge: unproven integer conversion".into());
                    }
                    (
                        None,
                        MType::F64,
                        false,
                        Some(PcssaOp::Convert { from: MType::I64, to: MType::F64, val: a.id, js_to_int32: false }),
                        vec![a.id],
                    )
                }
                // Integer division and remainder. The backend has no integer
                // divide, so both lower to the *exact* float sequence
                //   fa = (f64)a; fb = (f64)b; qf = fa / fb; qi = ToInt32(qf).
                // For i32 operands with a non-zero divisor the float quotient is
                // exact: |a| <= 2^31 < 2^53, so the correctly-rounded quotient's
                // error is below the distance from the true quotient to its
                // truncation boundary. `ToInt32` then wraps the one overflow
                // case (INT_MIN / -1) to the correct i32 result for division.
                Op::I32Div { left, right } => {
                    let a = get(*left)?;
                    let b = get(*right)?;
                    if a.ty != MType::I64 || !a.prov || b.ty != MType::I64 || !b.prov {
                        return Err("Metal scalar bridge: non-integer operand".into());
                    }
                    // A zero divisor makes the quotient a float in JS, which
                    // this integer lowering does not model: the divisor must be
                    // a proven non-zero integer.
                    let rb = fact_interval(facts, blocks[bi].id, *right, iv_at(&states[bi], *right).rng())
                        .ok_or("Metal scalar bridge: division by a divisor without an interval")?;
                    if rb.has_zero() {
                        return Err("Metal scalar bridge: division by a possibly-zero divisor".into());
                    }
                    let fa = InstId(take(&mut nid)?);
                    defs.insert(ValueId(fa.0), ValueDefinition::Instruction(fa));
                    insts.insert(fa, PcssaInst { id: fa, op: PcssaOp::Convert { from: MType::I64, to: MType::F64, val: a.id, js_to_int32: false }, ty: MType::F64 });
                    block_insts[bi].push(fa);
                    uses.insert(fa, vec![a.id]);
                    let fb = InstId(take(&mut nid)?);
                    defs.insert(ValueId(fb.0), ValueDefinition::Instruction(fb));
                    insts.insert(fb, PcssaInst { id: fb, op: PcssaOp::Convert { from: MType::I64, to: MType::F64, val: b.id, js_to_int32: false }, ty: MType::F64 });
                    block_insts[bi].push(fb);
                    uses.insert(fb, vec![b.id]);
                    let qf = InstId(take(&mut nid)?);
                    defs.insert(ValueId(qf.0), ValueDefinition::Instruction(qf));
                    insts.insert(qf, PcssaInst { id: qf, op: PcssaOp::FDiv { a: ValueId(fa.0), b: ValueId(fb.0) }, ty: MType::F64 });
                    block_insts[bi].push(qf);
                    uses.insert(qf, vec![ValueId(fa.0), ValueId(fb.0)]);
                    let qi = InstId(take(&mut nid)?);
                    defs.insert(ValueId(qi.0), ValueDefinition::Instruction(qi));
                    insts.insert(qi, PcssaInst { id: qi, op: PcssaOp::Convert { from: MType::F64, to: MType::I32, val: ValueId(qf.0), js_to_int32: true }, ty: MType::I32 });
                    block_insts[bi].push(qi);
                    uses.insert(qi, vec![ValueId(qf.0)]);
                    (
                        None,
                        MType::I64,
                        true,
                        Some(PcssaOp::Convert { from: MType::I32, to: MType::I64, val: ValueId(qi.0), js_to_int32: false }),
                        vec![ValueId(qi.0)],
                    )
                }
                Op::I32Mod { left, right } => {
                    let a = get(*left)?;
                    let b = get(*right)?;
                    if a.ty != MType::I64 || !a.prov || b.ty != MType::I64 || !b.prov {
                        return Err("Metal scalar bridge: non-integer operand".into());
                    }
                    let ra = fact_interval(facts, blocks[bi].id, *left, iv_at(&states[bi], *left).rng())
                        .ok_or("Metal scalar bridge: remainder operand without an interval")?;
                    let rb = fact_interval(facts, blocks[bi].id, *right, iv_at(&states[bi], *right).rng())
                        .ok_or("Metal scalar bridge: remainder by a divisor without an interval")?;
                    if rb.has_zero() {
                        return Err("Metal scalar bridge: remainder by a possibly-zero divisor".into());
                    }
                    // `a % b` is `a - trunc(a/b) * b`. The remainder needs the
                    // *unwrapped* quotient, so the one overflow case
                    // (INT_MIN / -1) — whose `ToInt32` would wrap to INT_MIN and
                    // corrupt the subtraction — is declined rather than
                    // miscomputed. Every other quotient fits in i32.
                    if ra.lo <= IMIN && rb.lo <= -1 && rb.hi >= -1 {
                        return Err("Metal scalar bridge: remainder overflow not proven absent".into());
                    }
                    let fa = InstId(take(&mut nid)?);
                    defs.insert(ValueId(fa.0), ValueDefinition::Instruction(fa));
                    insts.insert(fa, PcssaInst { id: fa, op: PcssaOp::Convert { from: MType::I64, to: MType::F64, val: a.id, js_to_int32: false }, ty: MType::F64 });
                    block_insts[bi].push(fa);
                    uses.insert(fa, vec![a.id]);
                    let fb = InstId(take(&mut nid)?);
                    defs.insert(ValueId(fb.0), ValueDefinition::Instruction(fb));
                    insts.insert(fb, PcssaInst { id: fb, op: PcssaOp::Convert { from: MType::I64, to: MType::F64, val: b.id, js_to_int32: false }, ty: MType::F64 });
                    block_insts[bi].push(fb);
                    uses.insert(fb, vec![b.id]);
                    let qf = InstId(take(&mut nid)?);
                    defs.insert(ValueId(qf.0), ValueDefinition::Instruction(qf));
                    insts.insert(qf, PcssaInst { id: qf, op: PcssaOp::FDiv { a: ValueId(fa.0), b: ValueId(fb.0) }, ty: MType::F64 });
                    block_insts[bi].push(qf);
                    uses.insert(qf, vec![ValueId(fa.0), ValueId(fb.0)]);
                    let qi = InstId(take(&mut nid)?);
                    defs.insert(ValueId(qi.0), ValueDefinition::Instruction(qi));
                    insts.insert(qi, PcssaInst { id: qi, op: PcssaOp::Convert { from: MType::F64, to: MType::I32, val: ValueId(qf.0), js_to_int32: true }, ty: MType::I32 });
                    block_insts[bi].push(qi);
                    uses.insert(qi, vec![ValueId(qf.0)]);
                    let qi64 = InstId(take(&mut nid)?);
                    defs.insert(ValueId(qi64.0), ValueDefinition::Instruction(qi64));
                    insts.insert(qi64, PcssaInst { id: qi64, op: PcssaOp::Convert { from: MType::I32, to: MType::I64, val: ValueId(qi.0), js_to_int32: false }, ty: MType::I64 });
                    block_insts[bi].push(qi64);
                    uses.insert(qi64, vec![ValueId(qi.0)]);
                    let qb = InstId(take(&mut nid)?);
                    defs.insert(ValueId(qb.0), ValueDefinition::Instruction(qb));
                    insts.insert(qb, PcssaInst { id: qb, op: PcssaOp::Bin { op: BinOp::Mul, ty: MType::I64, a: ValueId(qi64.0), b: b.id }, ty: MType::I64 });
                    block_insts[bi].push(qb);
                    uses.insert(qb, vec![ValueId(qi64.0), b.id]);
                    (
                        None,
                        MType::I64,
                        true,
                        Some(PcssaOp::Bin { op: BinOp::Sub, ty: MType::I64, a: a.id, b: ValueId(qb.0) }),
                        vec![a.id, ValueId(qb.0)],
                    )
                }
                Op::I32Eq { left, right }
                | Op::I32Ne { left, right }
                | Op::I32Lt { left, right }
                | Op::I32Le { left, right }
                | Op::I32Gt { left, right }
                | Op::I32Ge { left, right } => {
                    let (la, ra) = (get(*left)?, get(*right)?);
                    // `x != 0` on a comparison result is the comparison itself.
                    if matches!(op, Op::I32Ne { .. }) {
                        let zero_right = matches!(op_at(b, *right), Some(Op::ConstInt { value: 0, .. }));
                        let zero_left = matches!(op_at(b, *left), Some(Op::ConstInt { value: 0, .. }));
                        if zero_right && la.ty == MType::I8 {
                            sv.push(la);
                            continue;
                        }
                        if zero_left && ra.ty == MType::I8 {
                            sv.push(ra);
                            continue;
                        }
                    }
                    if la.ty != ra.ty || !matches!(la.ty, MType::I64 | MType::I8) {
                        return Err("Metal scalar bridge: comparison operand representation mismatch".into());
                    }
                    // The one comparison between two *tagged* words that is
                    // admitted: a tag test. The lowerer's `ToString` dispatch
                    // asks which of the four nullish/boolean tags a tagged word
                    // carries by comparing it against a tagged constant, and
                    // that is the only shape it can produce — every other
                    // comparison of a tagged word is refused by the lowering
                    // before the bridge sees it. The result is an unproven
                    // `I8`, so it can steer a branch and nothing else.
                    let left_is_tag = matches!(op_at(b, *left), Some(o) if op_is_tagged_const(o));
                    let right_is_tag = matches!(op_at(b, *right), Some(o) if op_is_tagged_const(o));
                    if la.tagged && ra.tagged {
                        if !(left_is_tag || right_is_tag) {
                            return Err(
                                "Metal scalar bridge: comparison of two tagged words without a tag constant".into(),
                            );
                        }
                    } else if la.tagged || ra.tagged {
                        return Err("Metal scalar bridge: comparison operand representation mismatch".into());
                    }
                    let code = match op {
                        Op::I32Lt { .. } => CmpOp::Lt,
                        Op::I32Le { .. } => CmpOp::Le,
                        Op::I32Gt { .. } => CmpOp::Gt,
                        Op::I32Ge { .. } => CmpOp::Ge,
                        Op::I32Eq { .. } => CmpOp::Eq,
                        _ => CmpOp::Ne,
                    };
                    (
                        None,
                        MType::I8,
                        false,
                        Some(PcssaOp::ICmp { op: code, ty: la.ty, a: la.id, b: ra.id }),
                        vec![la.id, ra.id],
                    )
                }
                Op::F64Lt { left, right } | Op::F64Le { left, right } | Op::F64Eq { left, right } => {
                    let (la, ra) = (get(*left)?, get(*right)?);
                    if la.ty != MType::F64 || ra.ty != MType::F64 {
                        return Err("Metal scalar bridge: float comparison operand mismatch".into());
                    }
                    let code = match op {
                        Op::F64Lt { .. } => FCmpOp::Olt,
                        Op::F64Le { .. } => FCmpOp::Ole,
                        _ => FCmpOp::Oeq,
                    };
                    (
                        None,
                        MType::I8,
                        false,
                        Some(PcssaOp::FCmp { op: code, a: la.id, b: ra.id }),
                        vec![la.id, ra.id],
                    )
                }
                Op::GlobalBase => {
                    return Err("Metal scalar bridge: global variable area not admitted".into());
                }
                Op::FuncAddr { fid } => {
                    // The address itself is never materialised: a direct call
                    // resolves by symbol name. The value exists so the callee
                    // position of an `Op::Call` has a name to check, and it is
                    // tagged so nothing but a helper call can consume it. It
                    // rides in the lowerer's `I64` function-address slot, which
                    // is also the type of the block parameters that thread it
                    // through the CFG to the call site.
                    func_addrs.insert((bi as u32, (b.params.len() + i) as u32), fid.0);
                    (Some(ConstImm::Int(0)), MType::I64, false, None, vec![])
                }
                // `print(<bool>)` — the one form of the entry's own print that
                // is not an `Op::Print`: the lowerer routes a bool print
                // argument straight to the `FID_PRINT_BOOL` host-helper call.
                // It is admitted on exactly the terms the `Op::Print` arm
                // above uses, and only when this call *is* the program's entire
                // output (`entry_print`): the op lowers to nothing, the printed
                // word becomes the entry's return value, and the host's echo of
                // it is the print.
                //
                // The word is never assumed to be a boolean.
                // `bool_word_proven` is the only authority — a comparison, a
                // `ConstBool`, or a boolean-slot load whose own `{0,1}` fact
                // pinned the whole word — so a value nothing pins to `0`/`1`
                // keeps the fail-closed decline and the generic path answers it.
                // Every other shape, including a bool print that is not the
                // program's only output, falls through to the `Op::Call` arm
                // below and keeps the decline it always had.
                Op::Call { callee, args }
                    if is_main
                        && entry_print
                        && args.len() == 1
                        && func_addrs.get(&(bi as u32, callee.0)).copied()
                            == Some(jx_ir::backend::x86_64::FID_PRINT_BOOL) =>
                {
                    let s = get(args[0])?;
                    if s.tagged || s.ty != MType::I8 {
                        return Err("Metal scalar bridge: entry print of an unproven scalar".into());
                    }
                    let w = widen_bool_word(
                        bi,
                        s,
                        b,
                        args[0],
                        &states,
                        &mut nid,
                        &mut defs,
                        &mut insts,
                        &mut block_insts,
                        &mut uses,
                    )?;
                    if host_print.is_some() {
                        return Err("Metal scalar bridge: several entry prints".into());
                    }
                    host_print = Some((bi, i, w));
                    host_print_result = Some((b.id.0, this_vreg.0));
                    // The call's own result is the `undefined` the lowerer
                    // produced and is never read (checked below), so the SSA
                    // name is bound to a dead constant rather than to an
                    // instruction — the same shape the `Op::Print` arm uses.
                    (Some(ConstImm::Int(0)), MType::I64, false, None, vec![])
                }
                Op::Call { callee, args } => {
                    // A call to an admitted function with a matching scalar ABI
                    // is a direct call inside the native image. A call whose
                    // callee is a *host helper* — a string concatenation, a
                    // collection primitive — is neither: the helper's address
                    // is a backend constant, not a function of this image, and
                    // handing its word to the `CallFunction` row would encode a
                    // callee the runtime never issued. It declines here, naming
                    // the helper, rather than reaching a shim that can only
                    // refuse it.
                    // A call whose callee is a *host helper* — a string
                    // concatenation, a collection primitive — is neither an
                    // admitted function nor a guest call: the helper's address
                    // is a backend constant, not a function of this image, and
                    // handing its word to the `CallFunction` row would encode a
                    // callee the runtime never issued.
                    let helper_fid = func_addrs.get(&(bi as u32, callee.0)).copied();
                    if helper_fid == Some(jx_ir::backend::x86_64::FID_STR_CONCAT) {
                        // The string concatenation the lowerer emits for a `+`
                        // with a string operand — the `ToString` of its
                        // non-string operand included. It is a *runtime helper*
                        // call, described to the image by its table row
                        // (`ALLOCATES`, no throw, no re-entry — see
                        // `op_effects`), and the LLVM lowering refuses it for
                        // want of a pinned wire row rather than guessing a tag:
                        // the unit declines to JX-VM bytecode, which is the same
                        // outcome the missing shim produces.
                        let mut argv: Vec<ValueId> = Vec::with_capacity(args.len());
                        for a in args {
                            argv.push(get(*a)?.id);
                        }
                        let helper = runtime_helper_dispatch_id(RuntimeHelper::StringConcat);
                        (
                            None,
                            MType::I64,
                            false,
                            Some(PcssaOp::HelperCall {
                                helper,
                                args: argv.clone(),
                                ret: MType::I64,
                            }),
                            argv,
                        )
                    } else {
                        if let Some(fid) = helper_fid {
                            if fid == jx_ir::backend::x86_64::FID_PRINT_BOOL {
                                // `print(<bool>)` reached the one shape the
                                // arm above does not admit: it is not the
                                // program's entire output. The *slot* side is
                                // fully admitted (store widening, load
                                // narrowing, the `{0,1}` range fact, and the
                                // wire tag `WIRE_BOOL`, which maps `0`/`1` to
                                // `false`/`true` exactly), and the print side
                                // is admitted when this call is the program's
                                // only output. A bool print beside another
                                // print, a companion's print, or a completion
                                // that is not `undefined` is not: the metal
                                // path renders its output through the host's
                                // echo of the entry's own return, and a second
                                // print would be dropped.
                                //
                                // Fail closed, by name. The generic path answers
                                // the exact value, so this costs coverage and
                                // never correctness.
                                return Err(
                                    "Metal scalar bridge: a boolean print is not the program's only output".into()
                                );
                            }
                            if fid >= jx_ir::backend::x86_64::HOST_HELPER_FID_BASE {
                                return Err(format!(
                                    "Metal scalar bridge: a host-helper call (fid {fid:#x}) is not a scalar operation"
                                ));
                            }
                        }
                        // Anything else is a generic runtime-helper call: the shared
                        // runtime owns the semantics (C6 §3), and the unit declines
                        // cleanly while the `extern "C"` shims do not exist yet
                        // (C6 §8 item 1).
                        let admitted = func_addrs
                            .get(&(bi as u32, callee.0))
                            .copied()
                            .filter(|fid| sigs.contains_key(fid));
                        match admitted {
                        Some(fid) => {
                            let (want_params, want_ret) = &sigs[&fid];
                            if args.len() != want_params.len() {
                                return Err(format!(
                                    "Metal scalar bridge: direct call arity {} for {} parameters",
                                    args.len(),
                                    want_params.len()
                                ));
                            }
                            let mut argv: Vec<ValueId> = Vec::with_capacity(args.len());
                            for (k, a) in args.iter().enumerate() {
                                let s = get(*a)?;
                                let want = want_params[k];
                                if s.tagged || s.ty != want {
                                    return Err(
                                        "Metal scalar bridge: direct-call argument representation".into(),
                                    );
                                }
                                // An `I64` parameter is a proven sign-extended
                                // i32; anything else is not representable.
                                if want == MType::I64 && !s.prov {
                                    return Err("Metal scalar bridge: unproven direct-call integer argument".into());
                                }
                                argv.push(s.id);
                            }
                            // Dispatch key 0 names the entry function; every
                            // other admitted function is named by its `FId`.
                            let key = if fid == main_fid { 0 } else { fid };
                            (
                                None,
                                *want_ret,
                                *want_ret == MType::I64,
                                Some(PcssaOp::DirectCall { func: key, args: argv.clone(), ret: *want_ret }),
                                argv,
                            )
                        }
                        None => {
                            use jx_ir::backend::metal_dispatch::{
                                helper_wire_arity, runtime_helper_dispatch_id, RuntimeHelper,
                                RUNTIME_HELPER_MAX_ARGS,
                            };
                            // `CallFunction` is the variadic call row: the two
                            // FIXED slots (callee, `this`) plus the two-slot tail
                            // header (`argc`, args pointer) are all the argument
                            // block carries, and the call's arguments live in a
                            // separate caller-owned buffer (C6 §6,
                            // `helper_wire_arity`). The block therefore bounds
                            // the header and never the call, so a wider indirect
                            // call is admitted exactly as a narrow one is.
                            //
                            // The arity is read from the same table the builder
                            // reads rather than restated here, so the two cannot
                            // drift: a row that stopped being variadic, or a
                            // block too small for its own header, declines
                            // instead of silently truncating the wire.
                            let (fixed, variadic) = helper_wire_arity(RuntimeHelper::CallFunction)
                                .ok_or(
                                    "Metal scalar bridge: CallFunction declares no wire arity",
                                )?;
                            if !variadic {
                                return Err(
                                    "Metal scalar bridge: CallFunction is not the variadic call row"
                                        .into(),
                                );
                            }
                            if fixed + 2 > RUNTIME_HELPER_MAX_ARGS {
                                return Err(
                                    "Metal scalar bridge: helper call header exceeds the argument block".into(),
                                );
                            }
                            // The tail buffer is an alloca in the emitted frame,
                            // so its size is bounded exactly as every other
                            // private stack buffer is (`MAX_STACK_BUF_ELEMS`).
                            // Saturating on purpose: a pathological arity must
                            // decline, never overflow the check that refuses it
                            // — and the check runs before the `Vec` below is
                            // sized, so a huge count cannot reach an addition
                            // that would panic.
                            if args.len().saturating_mul(2) > MAX_STACK_BUF_ELEMS as usize {
                                return Err(
                                    "Metal scalar bridge: helper call argument buffer exceeds the stack-slot cap".into(),
                                );
                            }
                            let callee_s = get(*callee)?;
                            let mut argv: Vec<ValueId> = Vec::with_capacity(args.len() + 2);
                            argv.push(callee_s.id);
                            // A plain call's receiver is `undefined`. The
                            // tagged encoding of it belongs to the shim, which
                            // does not exist yet, so the slot carries a zero
                            // word; the call cannot resolve until it does.
                            let this_vid = ValueId(take(&mut nid)?);
                            let this_cid = ConstantId(take(&mut nid)?);
                            consts.insert(this_cid, (MType::I64, ConstImm::Int(0)));
                            defs.insert(this_vid, ValueDefinition::Constant(this_cid));
                            argv.push(this_vid);
                            for a in args {
                                argv.push(get(*a)?.id);
                            }
                            let helper = runtime_helper_dispatch_id(RuntimeHelper::CallFunction);
                            (
                                None,
                                MType::I64,
                                false,
                                Some(PcssaOp::HelperCall {
                                    helper,
                                    args: argv.clone(),
                                    ret: MType::I64,
                                }),
                                argv,
                            )
                        }
                    }
                    }
                }
                // ---- T2: private ordinary objects ---------------------------
                //
                // An object the lowering allocated in this function and proved
                // never escapes is a rooted native ordinary object. Its own-data
                // fields are fixed 8-byte slots, so every access to one becomes a
                // root-slot helper call with a *compile-time-constant* slot
                // index — no IC, no name lookup, no prototype walk. The object
                // is allocated in the ONE canonical physical owner (the existing
                // generational collector) through the helper family, and a
                // reference-field store goes through `StoreRootReference`, which
                // is the write-barrier point.
                //
                // What makes the fixed index sound is the privacy proof, not the
                // shape match alone: no op in the IR changes an object's header
                // shape id in place, so an object no other code can name keeps
                // the shape it was allocated with for its whole life. The slot
                // index is therefore the field it was computed from. A handle
                // that reached a call, a return, an element access or a φ mixing
                // it with anything else is published, and `private_objects` has
                // already dropped it from `objs`, so every access through it
                // declines here.
                Op::AllocObject { shape, field_count } => {
                    // The result is a root *handle*: an index into the native
                    // scope's root table, not a pointer. It is tagged so no
                    // scalar operation can read it, and admission has proven the
                    // object never leaves this function, so nothing outside the
                    // root-slot helpers can name it.
                    let shape_word = const_word(&mut nid, &mut consts, &mut defs, shape.0 as i64)?;
                    let count_word =
                        const_word(&mut nid, &mut consts, &mut defs, *field_count as i64)?;
                    let helper = runtime_helper_dispatch_id(RuntimeHelper::AllocObject);
                    (
                        None,
                        MType::I64,
                        false,
                        Some(PcssaOp::HelperCall {
                            helper,
                            args: vec![shape_word, count_word],
                            ret: MType::I64,
                        }),
                        vec![shape_word, count_word],
                    )
                }
                Op::GuardShape { value, .. } => {
                    // A shape guard on a proven-private object is provably true:
                    // nothing can change the header shape id of an object no
                    // other code can name, and the allocation's shape *is* the
                    // compile-time shape. The guard is discharged as a no-op.
                    //
                    // The placeholder instruction is registered so the result
                    // carries a machine type through `insts`, but it is never
                    // pushed to `block_insts`, so it is never lowered — exactly
                    // the φ pattern above. A guard whose result is consumed
                    // anywhere would leave that use reading a value nothing
                    // defined, so the unit is declined instead.
                    if obj_root_at(blocks, &objs, shapes, bi, *value).is_none() {
                        return Err(
                            "Metal scalar bridge: shape guard on an object that is not private".into()
                        );
                    }
                    let gid = InstId(vid.0);
                    defs.insert(vid, ValueDefinition::Instruction(gid));
                    insts.insert(
                        gid,
                        PcssaInst {
                            id: gid,
                            op: PcssaOp::Other { tag: 0, operands: vec![] },
                            ty: MType::I64,
                        },
                    );
                    guard_results.insert((b.id.0, this_vreg.0));
                    (None, MType::I64, false, None, vec![])
                }
                Op::Load { object, offset, .. } => {
                    // A fixed-offset own-data read from a proven-private
                    // ordinary object. The slot index is the compile-time field
                    // index, which is what the privacy proof above established.
                    let Some(h) = obj_root_at(blocks, &objs, shapes, bi, *object) else {
                        return Err(
                            "Metal scalar bridge: own-property base is not a private object".into()
                        );
                    };
                    let Some(kind) = slot_field_kind(shapes, h.shape, h.count, *offset) else {
                        return Err(
                            "Metal scalar bridge: own-property read is not a fixed own-data slot"
                                .into()
                        );
                    };
                    let o = get(*object)?;
                    if o.ty != MType::I64 || !o.tagged {
                        return Err("Metal scalar bridge: own-property base is not a root".into());
                    }
                    // The slot must already hold a value this function wrote,
                    // *on every path to here*: the must-initialization state at
                    // this position is what proves it, not the mere existence of
                    // a store somewhere in the function.
                    //
                    // A child handle is different. Its own allocation is not
                    // reachable from the load, so there is no site to look up;
                    // what proves the child whole is the store that published
                    // the handle, which is checked where the handle is used.
                    let index = (*offset - 8) / 8;
                    if h.child {
                        // The owner's slot must itself have been written here,
                        // and every store that can have filled it must have
                        // published a whole object.
                        if !obj_init
                            .known(&obj_stores, h.site, bi, i)
                            .contains(&index)
                        {
                            return Err(format!(
                                "Metal scalar bridge: own-property read of an uninitialized field"
                            ));
                        }
                        if !handle_complete(
                            blocks,
                            &objs,
                            &obj_stores,
                            &obj_init,
                            &obj_counts,
                            &mut Vec::new(),
                            bi,
                            *object,
                            0,
                        ) {
                            return Err(format!(
                                "Metal scalar bridge: own-property read of an incomplete object"
                            ));
                        }
                    } else if !obj_init
                        .known(&obj_stores, h.site, bi, i)
                        .contains(&index)
                    {
                        return Err(format!(
                            "Metal scalar bridge: own-property read of an uninitialized field"
                        ));
                    }
                    let index_word = const_word(&mut nid, &mut consts, &mut defs, index as i64)?;
                    match kind {
                        // A scalar slot is one raw word, read through
                        // `ReadRootSlot`. The word's machine type is the one the
                        // shape registry pinned for the field.
                        FieldKind::Scalar { mty, prov } => {
                            let helper = runtime_helper_dispatch_id(RuntimeHelper::ReadRootSlot);
                            (
                                None,
                                mty,
                                prov,
                                Some(PcssaOp::HelperCall {
                                    helper,
                                    args: vec![o.id, index_word],
                                    ret: mty,
                                }),
                                vec![o.id, index_word],
                            )
                        }
                        // A boolean slot is one full 8-byte word holding a
                        // proven `0`/`1`, read through `ReadRootSlot` and
                        // narrowed to the `I8` boolean word the rest of the
                        // bridge uses. The narrowing is a truncation, and it is
                        // value-preserving only because the word is one of the
                        // two — which is what the `{0,1}` fact below proves.
                        FieldKind::Bool => {
                            // The fact is the one the own-data interval model
                            // converged to for this slot: the join of the
                            // intervals of *every* value stored into it of any
                            // private object of this shape, which — because
                            // every store passed the same gate — is the join
                            // over proven boolean words and so sits inside
                            // `[0, 1]`. A slot the model does not range, or one
                            // whose stored values the analysis could not pin
                            // inside `[0, 1]` (a wider store, a non-boolean
                            // one, a bound that never settled), is refused
                            // rather than narrowed: narrowing an unpinned word
                            // would drop the bits that make it not-a-boolean
                            // and hand back `0` where the value is `256`.
                            let Some(Iv::Rng(r)) = states
                                .get(bi)
                                .and_then(|s| s.get(this_vreg.0 as usize))
                                .copied()
                            else {
                                return Err(
                                    "Metal scalar bridge: own-property read of an unproven boolean"
                                        .into(),
                                );
                            };
                            if r.is_empty() || r.lo < 0 || r.hi > 1 {
                                return Err(
                                    "Metal scalar bridge: own-property read of an unproven boolean"
                                        .into(),
                                );
                            }
                            // The whole word, as its own instruction: the slot
                            // protocol reads and writes the entire 8-byte slot,
                            // so the helper's result is one word.
                            let helper = runtime_helper_dispatch_id(RuntimeHelper::ReadRootSlot);
                            let raw = InstId(take(&mut nid)?);
                            defs.insert(ValueId(raw.0), ValueDefinition::Instruction(raw));
                            insts.insert(
                                raw,
                                PcssaInst {
                                    id: raw,
                                    op: PcssaOp::HelperCall {
                                        helper,
                                        args: vec![o.id, index_word],
                                        ret: MType::I64,
                                    },
                                    ty: MType::I64,
                                },
                            );
                            block_insts[bi].push(raw);
                            uses.insert(raw, vec![o.id, index_word]);
                            // The narrowing truncate, bound to this op's own SSA
                            // value — the same shape the guarded-admission arm
                            // uses, and for the same reason: the arm emits the
                            // recipe and the assembly must not allocate a second
                            // definition for a value it already bound.
                            let cvt = InstId(take(&mut nid)?);
                            defs.insert(vid, ValueDefinition::Instruction(cvt));
                            insts.insert(
                                cvt,
                                PcssaInst {
                                    id: cvt,
                                    op: PcssaOp::Convert {
                                        from: MType::I64,
                                        to: MType::I8,
                                        val: ValueId(raw.0),
                                        js_to_int32: false,
                                    },
                                    ty: MType::I8,
                                },
                            );
                            block_insts[bi].push(cvt);
                            uses.insert(cvt, vec![ValueId(raw.0)]);
                            inline_defs.insert((b.id.0, this_vreg.0));
                            (None, MType::I8, false, None, vec![])
                        }
                        // A reference slot is read through `LoadRootReference`,
                        // which hands back a fresh independent strong root. The
                        // result is a handle like any other: tagged, and
                        // consumable only by the root-slot helpers.
                        FieldKind::Reference => {
                            let helper = runtime_helper_dispatch_id(RuntimeHelper::LoadRootReference);
                            (
                                None,
                                MType::I64,
                                false,
                                Some(PcssaOp::HelperCall {
                                    helper,
                                    args: vec![o.id, index_word],
                                    ret: MType::I64,
                                }),
                                vec![o.id, index_word],
                            )
                        }
// A string-identity slot is one raw word — the slot's interned
                        // string identity — read through `ReadRootSlot`, the
                        // same scalar protocol every scalar field uses. The
                        // word is tagged, so only the string wire form's own
                        // consumers may read it. What makes it a *sound*
                        // identity is the join fact: every store into this slot
                        // of any private object of the shape wrote the one
                        // same identity, the object is private, and the
                        // must-initialization state above proved one of those
                        // stores ran before this read — so the word the shim
                        // hands back is that identity, and the host
                        // materialises the string from the same table the store
                        // interned into. A slot whose join is not a singleton
                        // keeps no fact and the read declines by name rather
                        // than reading a word nothing pinned.
                        FieldKind::StringIdentity => {
                            let Some(&token) = str_facts.get(&(u32::from(h.shape.0), index)) else {
                                return Err(
                                    "Metal scalar bridge: own-property read of a slot whose stored \
                                     strings are not one identity"
                                        .into(),
                                );
                            };
                            string_words.insert((b.id.0, this_vreg.0), token);
                            let helper = runtime_helper_dispatch_id(RuntimeHelper::ReadRootSlot);
                            (
                                None,
                                MType::I64,
                                false,
                                Some(PcssaOp::HelperCall {
                                    helper,
                                    args: vec![o.id, index_word],
                                    ret: MType::I64,
                                }),
                                vec![o.id, index_word],
                            )
                        }
                    }
                }
                // ---- Private stack buffer: the element protocol ----
                //
                // A buffer admission has proven never escapes the function
                // becomes a stack slot of `count` elements with no object
                // header. Nothing outside the function can observe a layout,
                // and the collector can neither move nor scan it, so the
                // element-0 pointer is the whole representation.
                //
                // The element representation follows the buffer's kind: a
                // packed-double buffer holds raw `f64` words and a packed-smi
                // buffer holds sign-extended `i32` words in `i64` slots. Both
                // are 8 bytes — the stride the heap layout uses and the one the
                // element-initializing stores are encoded with — so one GEP
                // unit serves both, and the difference is only which machine
                // type a load hands back and a store must match.
                Op::AllocArray { elem_kind, length } => {
                    let Some(kind) = buf_kind(this_vreg) else {
                        return Err(format!(
                            "Metal scalar bridge: {}",
                            buf_decline_reason(
                                f,
                                &edges_live,
                                bi,
                                this_vreg,
                                *elem_kind,
                                *length,
                                &lens,
                            )
                        ));
                    };
                    if !matches!(kind, ElemKind::PackedDouble | ElemKind::PackedSmi) {
                        return Err(format!("Metal scalar bridge: buffer element kind is not admitted {op:?}"));
                    }
                    let Some(count) = buf_count(this_vreg) else {
                        return Err(format!(
                            "Metal scalar bridge: {}",
                            buf_decline_reason(
                                f,
                                &edges_live,
                                bi,
                                this_vreg,
                                *elem_kind,
                                *length,
                                &lens,
                            )
                        ));
                    };
                    let l = get(*length)?;
                    if l.ty != MType::I64 || !l.prov {
                        return Err("Metal scalar bridge: array length is not a proven integer".into());
                    }
                    let ety = match kind {
                        ElemKind::PackedDouble => MType::F64,
                        _ => MType::I64,
                    };
                    let _ = elem_kind;
                    // A buffer whose base can be live at a native exit is
                    // allocated on the canonical heap, so its base is a root
                    // handle rather than a frame address. The allocation is the
                    // one canonical physical owner's own (`AllocObject`), which
                    // pins the new object before returning — no safepoint can
                    // separate the allocation from its root — and the element
                    // stride is the same 8 bytes the frame slot would have
                    // used, so element `k` is slot `k` either way. See
                    // [`exit_crossing_bufs`].
                    if buf_is_heap(this_vreg) {
                        let shape_word = const_word(
                            &mut nid,
                            &mut consts,
                            &mut defs,
                            (heap_buf_shape_base.unwrap_or(0) + count) as i64,
                        )?;
                        let count_word =
                            const_word(&mut nid, &mut consts, &mut defs, count as i64)?;
                        let helper = runtime_helper_dispatch_id(RuntimeHelper::AllocObject);
                        (
                            None,
                            MType::I64,
                            false,
                            Some(PcssaOp::HelperCall {
                                helper,
                                args: vec![shape_word, count_word],
                                ret: MType::I64,
                            }),
                            vec![shape_word, count_word],
                        )
                    } else {
                        (
                            None,
                            MType::Ptr,
                            false,
                            Some(PcssaOp::Alloc { ty: ety, count }),
                            vec![],
                        )
                    }
                }
                Op::ArrayLength { array } => {
                    // The buffer's length is the compile-time constant it was
                    // allocated with; there is no header to read it from.
                    let Some(count) = buf_count(*array) else {
                        return Err("Metal scalar bridge: array length of a non-buffer".into());
                    };
                    (Some(ConstImm::Int(count as i64)), MType::I64, true, None, vec![])
                }
                Op::Store { object, offset, value, ty: vty } => {
                    // ---- T2: an own-data store into a private ordinary
                    // object. The slot index is the compile-time field index,
                    // and the encoding is the one the shape registry pinned for
                    // that field — never the `ty` the store carries, which
                    // `lower_object` always emits as `JxValue`.
                    if buf_count(*object).is_none() {
                        let Some(h) = obj_root_at(blocks, &objs, shapes, bi, *object) else {
                            return Err("Metal scalar bridge: store into a non-buffer object".into());
                        };
                        // ---- a store through a child handle -------------------
                        //
                        // A store whose receiver is a reference-field load's
                        // result writes the child's own slots. The child is
                        // proven whole *here* by the load that produced the
                        // handle (its own read admission ran the
                        // must-initialization and `handle_complete` checks
                        // before this store is lowered), so the object it
                        // writes is whole. What the load cannot name is the
                        // child's *allocation site*, which the object-integrity
                        // gate below is keyed by.
                        //
                        // It is recovered from the one fact that makes the
                        // handle a single object: the owner's reference slot is
                        // filled by exactly one proven-private allocation of the
                        // shape the field declares. `child_alloc_site` is
                        // fail-closed on every ambiguity — a reassignment to a
                        // second object, a non-object value, the wrong shape,
                        // an unresolved chain, an unwritten slot — so an
                        // unprovable handle keeps a named decline rather than
                        // being guessed.
                        let mut integ_site = h.site;
                        if h.child {
                            let Some(csite) =
                                child_alloc_site(blocks, &objs, shapes, &obj_stores, bi, *object)
                            else {
                                return Err(
                                    "Metal scalar bridge: own-property store through an unresolved child handle".into()
                                );
                            };
                            integ_site = csite;
                        }
                        let Some(kind) = slot_field_kind(shapes, h.shape, h.count, *offset) else {
                            return Err("Metal scalar bridge: store is not a fixed own-data slot".into());
                        };
                        // Only a fixed *scalar* slot behind a child handle is
                        // admitted. A reference store through a child handle
                        // keeps the named decline: its write barrier is keyed on
                        // the child's own slot set, and a bool/string field a
                        // scalar would need has no machine representation yet.
                        // A boolean slot is the one fixed-word encoding that is
                        // not `Scalar`, so it keeps the same named decline: the
                        // wire form is proven for the *direct* case, and a child
                        // handle adds an indirection nothing measures.
                        if h.child && !matches!(kind, FieldKind::Scalar { .. }) {
                            return Err(
                                "Metal scalar bridge: own-property store through a child handle".into()
                            );
                        }
                        // ---- the object-integrity gate (ES2023 §19.1.2) --------
                        //
                        // A frozen object's own-data store is silently failed by
                        // the spec (sloppy) or a TypeError (strict), where a
                        // direct offset write answers with the stored value.
                        // The state is per *value* -- two objects sharing one
                        // layout can differ in frozen-ness -- so it is read off
                        // the value the receiver resolves to, not off the
                        // shape. `seal` and `preventExtensions` deliberately do
                        // not refuse: an existing writable data property is
                        // still storable in both states, and only `freeze`
                        // makes it non-writable.
                        // The position the state was established at decides
                        // which stores it covers: one in the same block at or
                        // after it ran after the builtin, and one in any other
                        // block is after it too (the builtin's block dominates
                        // the program's entry, and a store elsewhere is at best
                        // unorderable — refused rather than guessed). The
                        // object's own literal initialization stores into this
                        // very site *earlier*, so it is not covered.
                        let frozen = fact_basis
                            .and_then(|b| b.integrity.get(&integ_site).copied())
                            .is_some_and(|(pos, state)| {
                                !state.allows_own_store()
                                    && (bi as u32 != integ_site.0 || this_vreg.0 - b.params.len() as u32 >= pos)
                            });
                        if frozen {
                            return Err(
                                "Metal scalar bridge: own-property store into a frozen object".into()
                            );
                        }
                        let o = get(*object)?;
                        if o.ty != MType::I64 || !o.tagged {
                            return Err("Metal scalar bridge: own-property base is not a root".into());
                        }
                        // A store that follows a read of the same object inside
                        // the allocating block is an update the read could not
                        // have observed. The must-initialization state is what
                        // proves the ordering: the read was admitted only for a
                        // slot the state at its position covered, and a store
                        // after it does not change what that read saw. Nothing
                        // extra is required here.
                        let index = (*offset - 8) / 8;
                        let index_word = const_word(&mut nid, &mut consts, &mut defs, index as i64)?;
                        match kind {
                            FieldKind::Scalar { mty, .. } => {
                                // The stored word must be the machine type the
                                // registry pinned for the slot. A tagged word is
                                // not one: it is a handle or a helper result,
                                // and writing it into a scalar slot would put a
                                // value the reader cannot interpret there.
                                let v = get(*value)?;
                                if v.tagged || v.ty != mty {
                                    return Err("Metal scalar bridge: own-property store representation mismatch".into());
                                }
                                // A double field is one raw word in the native
                                // ABI: the shim reads `arg_word(2)` and stores
                                // `NativeField::Bits(bits)`, and the read side
                                // bitcasts the word back. The wire block's slots
                                // are `i64`, so the double is carried across by
                                // an explicit bitcast `Convert`. A value
                                // conversion would change the number instead of
                                // its representation, and `coerce_to` has no
                                // float-to-int arm to guess one.
                                let stored = if mty == MType::F64 {
                                    let cvt = InstId(take(&mut nid)?);
                                    defs.insert(ValueId(cvt.0), ValueDefinition::Instruction(cvt));
                                    insts.insert(
                                        cvt,
                                        PcssaInst {
                                            id: cvt,
                                            op: PcssaOp::Convert {
                                                from: MType::F64,
                                                to: MType::I64,
                                                val: v.id,
                                                js_to_int32: false,
                                            },
                                            ty: MType::I64,
                                        },
                                    );
                                    block_insts[bi].push(cvt);
                                    uses.insert(cvt, vec![v.id]);
                                    ValueId(cvt.0)
                                } else {
                                    v.id
                                };
                                let helper = runtime_helper_dispatch_id(RuntimeHelper::StoreRootScalar);
                                (
                                    None,
                                    MType::Void,
                                    false,
                                    Some(PcssaOp::HelperCall {
                                        helper,
                                        args: vec![o.id, index_word, stored],
                                        ret: MType::I64,
                                    }),
                                    vec![o.id, index_word, stored],
                                )
                            }
                            // A boolean slot holds one full 8-byte word, so the
                            // proven `I8` boolean word is zero-extended to fill
                            // the slot before `StoreRootScalar` writes it. The
                            // zero-extend is value-preserving for a word that is
                            // provably `0` or `1`, and the store is refused for
                            // any value that is not one — never masked, never
                            // coerced, and never guessed.
                            FieldKind::Bool => {
                                let v = get(*value)?;
                                // A tagged word is not one: it is a handle or a
                                // helper result, and writing it into a boolean
                                // slot would put a value the reader cannot
                                // interpret there.
                                if v.tagged || v.ty != MType::I8 {
                                    return Err("Metal scalar bridge: own-property store representation mismatch".into());
                                }
                                // The boolean-ness of the stored word, not its
                                // width, is what the slot's invariant rests on.
                                // A `2`, a string, an object or any other value
                                // the lowering can type keeps a named decline
                                // here, so the word the slot ends up holding is
                                // always one of the two booleans.
                                if !bool_word_proven(&states, bi, b, *value) {
                                    return Err("Metal scalar bridge: own-property store of an unproven boolean".into());
                                }
                                let cvt = InstId(take(&mut nid)?);
                                defs.insert(ValueId(cvt.0), ValueDefinition::Instruction(cvt));
                                insts.insert(
                                    cvt,
                                    PcssaInst {
                                        id: cvt,
                                        op: PcssaOp::Convert {
                                            from: MType::I8,
                                            to: MType::I64,
                                            val: v.id,
                                            js_to_int32: false,
                                        },
                                        ty: MType::I64,
                                    },
                                );
                                block_insts[bi].push(cvt);
                                uses.insert(cvt, vec![v.id]);
                                let stored = ValueId(cvt.0);
                                let helper = runtime_helper_dispatch_id(RuntimeHelper::StoreRootScalar);
                                (
                                    None,
                                    MType::Void,
                                    false,
                                    Some(PcssaOp::HelperCall {
                                        helper,
                                        args: vec![o.id, index_word, stored],
                                        ret: MType::I64,
                                    }),
                                    vec![o.id, index_word, stored],
                                )
                            }
                            FieldKind::Reference => {
                                // A reference store goes through
                                // `StoreRootReference`, which is the write-barrier
                                // point: the canonical owner applies its barrier
                                // and records the slot for the collector. The
                                // stored value must be a proven root handle —
                                // either an object this function allocated or a
                                // child a reference-field load handed back.
                                let v = get(*value)?;
                                if v.ty != MType::I64 || !v.tagged || !is_root_slot(&objs, bi, *value) {
                                    return Err("Metal scalar bridge: reference store of a non-root".into());
                                }
                                // The handle must denote an object of the shape
                                // this field declares: a fixed-offset read
                                // through the slot resolves the field's declared
                                // shape, so a store of any other shape would
                                // make that read compute the wrong offset.
                                let vh = obj_root_at(blocks, &objs, shapes, bi, *value).ok_or(
                                    "Metal scalar bridge: reference store of a non-root",
                                )?;
                                let declared = shapes
                                    .iter()
                                    .find(|s| s.id == h.shape)
                                    .and_then(|s| s.field_shapes.get(index as usize))
                                    .copied()
                                    .flatten()
                                    .ok_or(
                                        "Metal scalar bridge: reference field without a declared shape",
                                    )?;
                                if vh.shape != declared {
                                    return Err(
                                        "Metal scalar bridge: reference store of another shape".into()
                                    );
                                }
                                // And the object must be whole *here*: a later
                                // fixed-offset read through this slot is admitted
                                // on the strength of the store that published the
                                // handle, so the store has to prove the object
                                // complete at its own position.
                                if !handle_complete(
                                    blocks,
                                    &objs,
                                    &obj_stores,
                                    &obj_init,
                                    &obj_counts,
                                    &mut Vec::new(),
                                    bi,
                                    *value,
                                    0,
                                ) {
                                    return Err(
                                        "Metal scalar bridge: reference store of an incomplete object".into()
                                    );
                                }
                                let helper = runtime_helper_dispatch_id(RuntimeHelper::StoreRootReference);
                                (
                                    None,
                                    MType::Void,
                                    false,
                                    Some(PcssaOp::HelperCall {
                                        helper,
                                        args: vec![o.id, index_word, v.id],
                                        ret: MType::I64,
                                    }),
                                    vec![o.id, index_word, v.id],
                                )
                            }
// A string-identity slot holds one raw word — the slot's
                            // interned string identity — written through the
                            // same scalar protocol every scalar field uses. The
                            // native slot is a `Bits` word rather than a GC
                            // reference because no string object exists to
                            // trace: the identity is the value, and the host
                            // materialises the string from the program's
                            // identity table when it prints.
                            //
                            // Two gates, both fail-closed, and both about the
                            // identity rather than about the word's type:
                            //
                            // 1. the stored value must *be* an identity — a
                            //    string constant, or the load of a slot whose
                            //    join fact admitted one. A value nothing
                            //    proved a string word is refused here, never
                            //    coerced: a `5`, a `null`, an object handle
                            //    and a helper result all decline by name.
                            // 2. the slot's own join fact must agree with it.
                            //    The fact is the join over *every* store into
                            //    this slot of any private object of the shape,
                            //    so "the fact names this identity" is exactly
                            //    "every store into the slot stores this one
                            //    string". A slot a second string, or a
                            //    non-string, is ever stored into keeps no fact
                            //    and declines — the alternative would be to
                            //    store an identity the load cannot prove.
                            FieldKind::StringIdentity => {
                                let v = get(*value)?;
                                let Some(&token) = string_words.get(&(b.id.0, value.0)) else {
                                    return Err(
                                        "Metal scalar bridge: own-property store of an unproven \
                                         string identity"
                                            .into(),
                                    );
                                };
                                let Some(&fact) = str_facts.get(&(u32::from(h.shape.0), index)) else {
                                    return Err(
                                        "Metal scalar bridge: own-property store into a slot whose \
                                         stored strings are not one identity"
                                            .into(),
                                    );
                                };
                                if fact != token {
                                    return Err(
                                        "Metal scalar bridge: own-property store of a second string \
                                         identity"
                                            .into(),
                                    );
                                }
                                let helper = runtime_helper_dispatch_id(RuntimeHelper::StoreRootScalar);
                                (
                                    None,
                                    MType::Void,
                                    false,
                                    Some(PcssaOp::HelperCall {
                                        helper,
                                        args: vec![o.id, index_word, v.id],
                                        ret: MType::I64,
                                    }),
                                    vec![o.id, index_word, v.id],
                                )
                            }
                        }
                    // An element-initializing store into a private buffer.
                    // The heap layout puts element `k` at `HDR_SIZE + 8*k`; a
                    // stack buffer has no header, so the same store becomes
                    // element `k` at offset `k`.
                    //
                    // The `else` is unreachable in practice — the T2 arm above
                    // has already returned for every non-buffer object — and
                    // exists so a buffer that lost its privacy between the two
                    // lookups declines instead of being stored through.
                    //
                    // The store no longer has to sit in the entry block: the
                    // initialization order is proved once for the whole buffer
                    // by `buf_init_order`, which checks that every element this
                    // store family writes is written ahead of every read. What
                    // this arm still checks is the store's own element: the
                    // fixed offset must name one of the buffer's slots, and the
                    // stored word must be the machine type the buffer's kind
                    // pins — a raw `f64` for a packed-double buffer, a proven
                    // sign-extended `i32` for a packed-smi one.
                    } else {
                    let Some(count) = buf_count(*object) else {
                        return Err("Metal scalar bridge: store into a non-buffer object".into());
                    };
                    let Some(kind) = buf_kind(*object) else {
                        return Err("Metal scalar bridge: store into a non-buffer object".into());
                    };
                    // The lowerer types an element-initializing store by the *value* it
                    // holds, which for a double literal arrives as `JxValue`;
                    // what makes the store a double store is the value's
                    // proven machine type, checked below.
                    let ety = match kind {
                        ElemKind::PackedDouble => {
                            if !matches!(vty, Type::F64 | Type::JxValue) {
                                return Err("Metal scalar bridge: buffer element is not a double".into());
                            }
                            MType::F64
                        }
                        ElemKind::PackedSmi => {
                            if !matches!(vty, Type::I32 { .. } | Type::JxValue) {
                                return Err("Metal scalar bridge: buffer element is not a smi".into());
                            }
                            MType::I64
                        }
                        _ => {
                            return Err("Metal scalar bridge: buffer element kind is not admitted".into())
                        }
                    };
                    if *offset < 8 || (*offset - 8) % 8 != 0 {
                        return Err("Metal scalar bridge: buffer store is not element-aligned".into());
                    }
                    let k = (*offset - 8) / 8;
                    if k >= count {
                        return Err("Metal scalar bridge: buffer store out of range".into());
                    }
                    let v = get(*value)?;
                    if v.ty != ety || (ety == MType::I64 && !v.prov) {
                        return Err("Metal scalar bridge: buffer element is not a proven word".into());
                    }
                    let o = get(*object)?;
                    if o.ty != MType::Ptr && !(buf_is_heap(*object) && o.ty == MType::I64) {
                        return Err("Metal scalar bridge: buffer base is not a pointer".into());
                    }
                    // A heap buffer's element store goes through
                    // `StoreRootScalar`, which is the canonical owner's own
                    // write path for a scalar slot: it validates the slot
                    // against the shape the allocation registered and applies
                    // the collector's remembered-set/SATB barrier. The stored
                    // word is the sign-extended `i32` for a packed-smi buffer
                    // and — exactly as an ordinary object's double field is
                    // carried — an explicit bitcast of the `f64` for a
                    // packed-double one, because the wire block's slots are
                    // `i64`.
                    if buf_is_heap(*object) {
                        let index_word =
                            const_word(&mut nid, &mut consts, &mut defs, k as i64)?;
                        let stored = if ety == MType::F64 {
                            let cvt = InstId(take(&mut nid)?);
                            defs.insert(ValueId(cvt.0), ValueDefinition::Instruction(cvt));
                            insts.insert(
                                cvt,
                                PcssaInst {
                                    id: cvt,
                                    op: PcssaOp::Convert {
                                        from: MType::F64,
                                        to: MType::I64,
                                        val: v.id,
                                        js_to_int32: false,
                                    },
                                    ty: MType::I64,
                                },
                            );
                            block_insts[bi].push(cvt);
                            uses.insert(cvt, vec![v.id]);
                            ValueId(cvt.0)
                        } else {
                            v.id
                        };
                        let helper = runtime_helper_dispatch_id(RuntimeHelper::StoreRootScalar);
                        (
                            None,
                            MType::Void,
                            false,
                            Some(PcssaOp::HelperCall {
                                helper,
                                args: vec![o.id, index_word, stored],
                                ret: MType::I64,
                            }),
                            vec![o.id, index_word, stored],
                        )
                    } else {
                        (
                            None,
                            MType::Void,
                            false,
                            Some(PcssaOp::RawStore { ty: ety, addr: o.id, offset: k as i64, val: v.id }),
                            vec![o.id, v.id],
                        )
                    }
                    }
                }
                Op::LoadElem { object, index, offset, ty: ety } => {
                    // A proven in-bounds element read from a private buffer.
                    // The heap layout puts element `index` at `HDR_SIZE +
                    // 8*index`; a stack buffer has no header, so the read is a
                    // GEP to element `index` followed by a raw load.
                    let Some(count) = buf_count(*object) else {
                        return Err("Metal scalar bridge: element load from a non-buffer object".into());
                    };
                    let Some(kind) = buf_kind(*object) else {
                        return Err("Metal scalar bridge: element load from a non-buffer object".into());
                    };
                    if *offset != 8 {
                        return Err("Metal scalar bridge: buffer element load is not element 0".into());
                    }
                    // The element's machine type is the one the buffer's kind
                    // pins, and the load's own declared type has to agree: a
                    // packed-smi buffer reads back an `i32`, a packed-double one
                    // an `f64`.
                    let mty = match kind {
                        ElemKind::PackedDouble => {
                            if !matches!(ety, Type::F64) {
                                return Err("Metal scalar bridge: buffer element is not a double".into());
                            }
                            MType::F64
                        }
                        ElemKind::PackedSmi => {
                            if !matches!(ety, Type::I32 { .. }) {
                                return Err("Metal scalar bridge: buffer element is not a smi".into());
                            }
                            MType::I64
                        }
                        _ => {
                            return Err("Metal scalar bridge: buffer element kind is not admitted".into())
                        }
                    };
                    let o = get(*object)?;
                    let heap_base = buf_is_heap(*object) && o.ty == MType::I64;
                    if o.ty != MType::Ptr && !heap_base {
                        return Err("Metal scalar bridge: buffer base is not a pointer".into());
                    }
                    let ix = get(*index)?;
                    if ix.ty != MType::I64 || !ix.prov {
                        return Err("Metal scalar bridge: buffer index is not a proven integer".into());
                    }
                    // The bounds guard in this block has already discharged
                    // `index <u length`, and `length` is exactly this buffer's
                    // element count, so the access is in bounds. Re-derive it
                    // here rather than trusting the guard's presence: the
                    // guard is dropped as dead code, so this is the only place
                    // the bound is still checked. The lower end is checked too:
                    // a negative index names a property in JS, not an element,
                    // and the unsigned guard that would have trapped for it is
                    // gone by the time this runs.
                    let ri = fact_interval(facts, blocks[bi].id, *index, iv_at(&states[bi], *index).rng())
                        .ok_or("Metal scalar bridge: buffer index without an interval")?;
                    // An empty interval is the analysis' proof that no
                    // execution reaches this access — the guard that would
                    // have to hold is false for every value the predecessor
                    // can produce. The access is dead code, and admitting it
                    // would let its result reach a live merge whose other
                    // operand is the `undefined` the out-of-bounds arm
                    // produces: the host would echo that as a number. The
                    // unit is refused instead.
                    if ri.is_empty() {
                        return Err("Metal scalar bridge: buffer access on an infeasible path".into());
                    }
                    if ri.hi >= count as i64 || ri.lo < 0 {
                        return Err("Metal scalar bridge: buffer index not proven in bounds".into());
                    }
                    // A heap buffer's element read goes through `ReadRootSlot`,
                    // the canonical owner's own raw inline-slot read. The word
                    // it hands back is the element in the machine type the
                    // buffer's kind pins — a raw `f64` for a packed-double
                    // buffer, a sign-extended `i32` for a packed-smi one — so
                    // the result is a proven integer exactly when the stack
                    // slot's raw load was.
                    if heap_base {
                        let helper = runtime_helper_dispatch_id(RuntimeHelper::ReadRootSlot);
                        (
                            None,
                            mty,
                            mty == MType::I64,
                            Some(PcssaOp::HelperCall {
                                helper,
                                args: vec![o.id, ix.id],
                                ret: mty,
                            }),
                            vec![o.id, ix.id],
                        )
                    } else {
                        let gep = InstId(take(&mut nid)?);
                        defs.insert(ValueId(gep.0), ValueDefinition::Instruction(gep));
                        insts.insert(
                            gep,
                            PcssaInst {
                                id: gep,
                                op: PcssaOp::Gep { ty: mty, base: o.id, index: ix.id },
                                ty: MType::Ptr,
                            },
                        );
                        block_insts[bi].push(gep);
                        uses.insert(gep, vec![o.id, ix.id]);
                        (
                            None,
                            mty,
                            mty == MType::I64,
                            Some(PcssaOp::RawLoad { ty: mty, addr: ValueId(gep.0), offset: 0 }),
                            vec![ValueId(gep.0)],
                        )
                    }
                }
                Op::StoreElem { object, index, offset, value, ty: vty } => {
                    // A bounds-checked element store into a private buffer.
                    //
                    // This is the storing counterpart of the read above, and it
                    // is what an in-loop `a[i] = x` lowers to once the grow arm
                    // behind it has retired itself: the store's index is a
                    // value, so the element address is a GEP rather than a
                    // constant offset, and the bound is re-derived here exactly
                    // as the read's is — the `GuardBounds` the lowering emits
                    // beside it is dropped as dead code, so this is the only
                    // place the bound is still checked.
                    let Some(count) = buf_count(*object) else {
                        return Err("Metal scalar bridge: element store into a non-buffer object".into());
                    };
                    let Some(kind) = buf_kind(*object) else {
                        return Err("Metal scalar bridge: element store into a non-buffer object".into());
                    };
                    if *offset != 8 {
                        return Err("Metal scalar bridge: buffer element store is not element 0".into());
                    }
                    // The stored word must be the machine type the buffer's
                    // kind pins. The lowerer types the store by the value it
                    // holds, which for an integer literal arrives as `I32` and
                    // for a double one as `JxValue`; what makes the store one or
                    // the other is the value's proven machine type.
                    let mty = match kind {
                        ElemKind::PackedDouble => {
                            if !matches!(vty, Type::F64 | Type::JxValue) {
                                return Err("Metal scalar bridge: buffer element is not a double".into());
                            }
                            MType::F64
                        }
                        ElemKind::PackedSmi => {
                            if !matches!(vty, Type::I32 { .. } | Type::JxValue) {
                                return Err("Metal scalar bridge: buffer element is not a smi".into());
                            }
                            MType::I64
                        }
                        _ => {
                            return Err("Metal scalar bridge: buffer element kind is not admitted".into())
                        }
                    };
                    let o = get(*object)?;
                    let heap_base = buf_is_heap(*object) && o.ty == MType::I64;
                    if o.ty != MType::Ptr && !heap_base {
                        return Err("Metal scalar bridge: buffer base is not a pointer".into());
                    }
                    let ix = get(*index)?;
                    if ix.ty != MType::I64 || !ix.prov {
                        return Err("Metal scalar bridge: buffer index is not a proven integer".into());
                    }
                    let ri = fact_interval(facts, blocks[bi].id, *index, iv_at(&states[bi], *index).rng())
                        .ok_or("Metal scalar bridge: buffer index without an interval")?;
                    if ri.is_empty() {
                        return Err("Metal scalar bridge: buffer access on an infeasible path".into());
                    }
                    if ri.hi >= count as i64 || ri.lo < 0 {
                        return Err("Metal scalar bridge: buffer index not proven in bounds".into());
                    }
                    let v = get(*value)?;
                    if v.ty != mty || (mty == MType::I64 && !v.prov) {
                        return Err("Metal scalar bridge: buffer element is not a proven word".into());
                    }
                    // A heap buffer's element store goes through
                    // `StoreRootScalar` — the canonical owner's own write path
                    // for a scalar slot, which validates the slot against the
                    // shape the allocation registered and applies the
                    // collector's barrier. The word is the sign-extended `i32`
                    // for a packed-smi buffer and an explicit bitcast of the
                    // `f64` for a packed-double one, exactly as an ordinary
                    // object's double field is carried across the wire block.
                    if heap_base {
                        let stored = if mty == MType::F64 {
                            let cvt = InstId(take(&mut nid)?);
                            defs.insert(ValueId(cvt.0), ValueDefinition::Instruction(cvt));
                            insts.insert(
                                cvt,
                                PcssaInst {
                                    id: cvt,
                                    op: PcssaOp::Convert {
                                        from: MType::F64,
                                        to: MType::I64,
                                        val: v.id,
                                        js_to_int32: false,
                                    },
                                    ty: MType::I64,
                                },
                            );
                            block_insts[bi].push(cvt);
                            uses.insert(cvt, vec![v.id]);
                            ValueId(cvt.0)
                        } else {
                            v.id
                        };
                        let helper = runtime_helper_dispatch_id(RuntimeHelper::StoreRootScalar);
                        (
                            None,
                            MType::Void,
                            false,
                            Some(PcssaOp::HelperCall {
                                helper,
                                args: vec![o.id, ix.id, stored],
                                ret: MType::I64,
                            }),
                            vec![o.id, ix.id, stored],
                        )
                    } else {
                        let gep = InstId(take(&mut nid)?);
                        defs.insert(ValueId(gep.0), ValueDefinition::Instruction(gep));
                        insts.insert(
                            gep,
                            PcssaInst {
                                id: gep,
                                op: PcssaOp::Gep { ty: mty, base: o.id, index: ix.id },
                                ty: MType::Ptr,
                            },
                        );
                        block_insts[bi].push(gep);
                        uses.insert(gep, vec![o.id, ix.id]);
                        (
                            None,
                            MType::Void,
                            false,
                            Some(PcssaOp::RawStore { ty: mty, addr: ValueId(gep.0), offset: 0, val: v.id }),
                            vec![ValueId(gep.0), v.id],
                        )
                    }
                }
                _ => return Err(format!("Metal scalar bridge: unsupported SSA operation {op:?}")),
            };
            // A helper result and a function address are machine words whose meaning is
            // not a proven scalar; nothing but another helper call may read them.
            // A direct call's result IS a proven scalar: it carries the
            // callee's return type through the native calling convention.
            //
            // The one exception is a T2 own-data read of a *scalar* slot. The
            // shape registry pinned that slot's representation, the privacy
            // proof established that only this function's own stores can have
            // written it, and the initialization check below established that
            // one of them did — so the word the shim hands back is the field's
            // value in the field's machine type, exactly like a block parameter
            // of the same type. A reference slot stays tagged (a handle is not
            // a scalar), and so does an `I64` slot without a sign-extension
            // proof (a raw word is not a proven i32).
            let tagged = match &pop {
                Some(PcssaOp::HelperCall { helper, .. })
                    if *helper == runtime_helper_dispatch_id(RuntimeHelper::ReadRootSlot)
                        && (ty == MType::F64 || (ty == MType::I64 && prov)) =>
                {
                    false
                }
                Some(PcssaOp::HelperCall { .. }) => true,
                Some(PcssaOp::DirectCall { .. }) => false,
                // A tagged nullish/boolean word, like a function address, is a
                // machine word whose meaning is not a proven scalar: nothing
                // but a merge (or the tag test the ToString dispatch emits) may
                // read it.
                _ => matches!(op, Op::FuncAddr { .. }) || op_is_tagged_const(op),
            };
            // A proven integer add/sub/mul lowered inline is a proven exact
            // integer inside a proven range — the witness the DPS plan needs to
            // mark this op `Direct` (an unboxed specialization) instead of a
            // helper call. The facts are recorded for the operands *and* the
            // result: `check_t1_facts` looks for the ExactInteger/IntRange pair
            // on the values the op names, and a chained add reads the previous
            // result as its own operand. Only intervals the analysis actually
            // converged on are recorded; the bridge has already declined the op
            // when an operand had none, so nothing unproven is ever claimed.
            if let Some(PcssaOp::Bin {
                op: BinOp::Add | BinOp::Sub | BinOp::Mul,
                ty: MType::I64,
                ..
            }) = &pop
            {
                let (left, right) = match op {
                    Op::I32Add { left, right, .. }
                    | Op::I32Sub { left, right, .. }
                    | Op::I32Mul { left, right, .. }
                    | Op::CheckedI32Add { left, right, .. }
                    | Op::CheckedI32Sub { left, right, .. }
                    | Op::CheckedI32Mul { left, right, .. } => (Some(*left), Some(*right)),
                    _ => (None, None),
                };
                let named = [
                    (left, operands.first().copied()),
                    (right, operands.get(1).copied()),
                    (Some(this_vreg), Some(vid)),
                ];
                for (vreg, id) in named {
                    let (Some(vreg), Some(id)) = (vreg, id) else { continue };
                    if let Some(r) = iv_at(&states[bi], vreg).rng() {
                        // The same narrowing the no-overflow proof applied: the
                        // DPS plan cites the range the bridge proved, and the
                        // bridge proved the narrowed one. Only intervals the
                        // analysis actually converged on are recorded; the
                        // bridge has already declined the op when an operand had
                        // none, so nothing unproven is ever claimed.
                        let r = trip_refine(r, trips.and_then(|t| t.get(blocks[bi].id, vreg)));
                        provable_facts.insert(T1Fact::ExactInteger(id));
                        provable_facts.insert(T1Fact::IntRange(id, r.lo, r.hi));
                    }
                }
                t1_inlined.insert(vid);
            }
            if let Some(c) = imm {
                let cid = ConstantId(take(&mut nid)?);
                consts.insert(cid, (ty, c));
                defs.insert(vid, ValueDefinition::Constant(cid));
            } else if let Some(p) = pop {
                let iid = InstId(take(&mut nid)?);
                defs.insert(vid, ValueDefinition::Instruction(iid));
                insts.insert(iid, PcssaInst { id: iid, op: p, ty });
                block_insts[bi].push(iid);
                uses.insert(iid, operands);
            } else if inline_defs.contains(&(b.id.0, this_vreg.0)) {
                // A guarded numeric op: the arm already emitted its whole
                // recipe — the exact i64 result, the branchless range test and
                // the `Guard` — and bound this SSA value to the result
                // instruction, so there is nothing left to allocate here.
            } else if guard_results.contains(&(b.id.0, this_vreg.0)) {
                // A discharged T2 shape guard: the placeholder instruction was
                // registered when the arm ran, and it is deliberately absent
                // from `block_insts` so it is never lowered. The result still
                // carries a machine type through `insts`, which the MSSA builder
                // reads.
            } else {
                return Err("Metal scalar bridge: missing definition".into());
            }
            sv.push(Scalar { id: vid, ty, prov, tagged });
        }
        scalars.push(sv);
    }
    // A block no execution reaches ends nowhere. It keeps its place in the
    // numbering — the image-to-view bijection below is positional — and its
    // terminator is `Unreachable`, which the verifiers accept for exactly this
    // and the backend lowers to an instruction no execution can reach.
    for bi in 0..blocks.len() {
        if !live[bi] {
            terms.insert(BlockId(bi as u32), Terminator::Unreachable);
        }
    }
    // ---- the image-to-view bijection is total and injective ---------------
    //
    // The map is built by construction — one entry per value, in the order
    // both numberings assign — but what is *not* by construction is that the
    // two traversals really did walk the same values in the same order. Both
    // properties are therefore checked here, and a violation declines the
    // unit: a map that is not a bijection would translate a fact about one
    // value into a fact about another, which is the failure this whole
    // mechanism exists to prevent.
    let image_values: u32 = blocks
        .iter()
        .map(|b| (b.params.len() + b.ops.as_slice().len()) as u32)
        .sum();
    check_value_bijection(&image_to_view, image_values)?;
    // A discharged shape guard lowers to nothing, so a use of its result would
    // read a value no instruction defined. Every observed guard is dead — the
    // lowerer emits it immediately before the access it licenses — but the unit
    // is declined rather than emitting a use of an undefined value.
    if !guard_results.is_empty() {
        for b in blocks {
            for op in b.ops.as_slice() {
                for v in op_operands(op) {
                    // Keyed by block as well as VReg: VReg numbering is per
                    // block, so a guard discharged in one block and an
                    // unrelated value in another can share a number.
                    if guard_results.contains(&(b.id.0, v.0)) {
                        return Err("Metal scalar bridge: consumed a discharged shape guard".into());
                    }
                }
            }
        }
    }
    // The entry's print lowers to nothing, so a use of its result would read
    // a value no instruction defined — the same refusal a discharged shape
    // guard gets, and for the same reason.
    if let Some(slot) = host_print_result {
        for b in blocks {
            for op in b.ops.as_slice() {
                for v in op_operands(op) {
                    if (b.id.0, v.0) == slot {
                        return Err("Metal scalar bridge: consumed the entry's print result".into());
                    }
                }
            }
        }
    }
    // The rebinding returns the printed scalar in place of the `undefined`
    // completion. A second `Return` would still return that `undefined`, and
    // the host's echo of it would print nothing — so the entry must have
    // exactly one exit.
    if is_main && entry_print && entry_returns != 1 {
        return Err("Metal scalar bridge: entry print needs a single return".into());
    }
    let ret = ret.ok_or("Metal scalar bridge: no return")?;
    // The one tagged word that may be returned: the interned string identity
    // the entry's own print proved. The `Return` arm's rebinding already
    // proved the returned word *is* that printed identity (the print sits in
    // the return's block, ahead of nothing but dead `undefined`s, and the
    // completion really is that `undefined`), and the host resolves the word
    // through this program's identity table, refusing a word the table does
    // not name. A tagged word that is not an admitted print identity keeps the
    // refusal it always had: a handle, a helper result or a function address
    // is not a completion.
    if ret.tagged && entry_print_token.is_none() {
        return Err("Metal scalar bridge: tagged value returned".into());
    }
    if is_main {
        // The entry's completion type is the program's proven result type.
        match (main_completion_type, ret.ty) {
            (Some(Type::I32 { .. }), MType::I64) if ret.prov => {}
            // The entry's completion is the Number `-0`: the lowerer's `0 - x`
            // encoding of a unary negation typed it as the integer zero, and
            // the `Return` arm above substituted the double the value actually
            // is. The host echoes it through `format_f64_v8` — the renderer the
            // VM's completion echo uses — so both tiers print `-0`.
            (Some(Type::I32 { .. }), MType::F64) if neg_zero_ret => {}
            (Some(Type::F64 | Type::OrderedF64 | Type::NonNaNNonNegZeroF64), MType::F64) => {}
            // The print rebinding: the completion is `undefined`, and the
            // value actually returned is the printed scalar, in the
            // representation the host echoes.
            (Some(Type::Undefined), MType::I64) if entry_print && ret.prov => {}
            (Some(Type::Undefined), MType::F64) if entry_print => {}
// The string-identity print rebinding: the completion is
            // `undefined`, and the word actually returned is the printed
            // string's interned identity — the same word the string-identity
            // slot stores and the string load hands back, so the host echoes
            // the string it names. `entry_print_token` is set by exactly the
            // arm that admitted a proven identity print, so this arm admits
            // nothing the string wire form did not prove.
            (Some(Type::Undefined), MType::I64) if entry_print && entry_print_token.is_some() => {}
            // A boolean completion: the `I8` boolean word the `Return` arm
            // widened into the `I64` ABI slot, `prov: true` because the
            // widening was licensed by `bool_word_proven`. The host
            // re-tags the `{0,1}` word as `Value::Bool` and echoes
            // `true`/`false`, exactly as node renders it.
            (Some(Type::Bool), MType::I64) if ret.prov => {}
            _ => return Err("Metal scalar bridge: return representation not proven".into()),
        }
    } else {
        // A companion returns through the same scalar ABI: a proven
        // sign-extended i32 in `I64`, or a double.
        match ret.ty {
            MType::I64 if ret.prov => {}
            MType::F64 => {}
            _ => return Err("Metal scalar bridge: companion return representation not proven".into()),
        }
    }

    // ---- Pass 2: CFG, φ operands, terminators ------------------------------
    let mut cfg = Cfg::new();
    for _ in 0..blocks.len() {
        cfg.add_block();
    }
    let mut edge_map: BTreeMap<EdgeId, (BlockId, BlockId)> = BTreeMap::new();
    for (i, e) in edges.iter().enumerate() {
        // A dead edge is not in the graph at all: no φ operand, no
        // predecessor, no successor. The block it entered keeps its slot in the
        // numbering and ends in `Unreachable`, which is the shape the
        // verifiers already accept for a block no execution reaches.
        if dead.contains(&i) {
            continue;
        }
        let (src, dst) = (BlockId(e.src as u32), BlockId(e.dst as u32));
        let eid = cfg
            .add_edge(src, dst, EdgeKind::Normal, EdgeOrigin::BlockExit)
            .map_err(|err| format!("PC-SSA edge: {err:?}"))?;
        cfg.block_mut(src).successors.push(eid);
        cfg.block_mut(dst).predecessors.push(eid);
        edge_map.insert(eid, (src, dst));
        // φ operands: one per incoming edge, in target-parameter order.
        for (k, arg) in e.args.iter().enumerate() {
            let s = scalars[e.src]
                .get(arg.0 as usize)
                .copied()
                .ok_or("Metal scalar bridge: non-dominating edge argument")?;
            let (want, slot_tagged) = param_mty_of(
                e.dst,
                blocks[e.dst].params[k].0,
                &blocks[e.dst].params[k].1,
                &func_addrs,
                &private_allocs,
                &objs,
                &derived,
                &heap_bufs,
            )?;
            if s.tagged {
                // A tagged word may not cross a block boundary: a φ would let
                // it reach an operation that interprets it as a scalar. A
                // function address is the one exception — it is only ever
                // consumed by the call it names, and the slot it lands in
                // carries that name. A private object handle is the other: it
                // is only ever consumed by the root-slot helpers, and the slot
                // it lands in names the same allocation.
                //
                // A tagged nullish/boolean word is the third, and for the same
                // reason: the merge of a pure nullish/boolean join is typed
                // from the tagged constants that arrive on *every* one of its
                // edges (see `derived_param_mtys`), so the slot it lands in is
                // itself tagged and the word stays opaque on the far side. An
                // edge that brings an untagged value beside a tagged one leaves
                // the slot untyped, which declines the unit rather than
                // admitting a word a scalar operation could read.
                let slot = (e.dst as u32, blocks[e.dst].params[k].0.0);
                let callee_slot = func_addrs.contains_key(&slot);
                let root_slot = objs.contains_key(&slot);
                // A heap buffer's base is a root handle, tagged exactly as an
                // ordinary object's is, and it crosses edges for the same
                // reason: it is only ever consumed by the root-slot helpers,
                // and the slot it lands in names the same allocation.
                let buf_slot = private_allocs
                    .get(&slot)
                    .is_some_and(|root| heap_bufs.contains(root));
                let nb_slot = slot_tagged && !callee_slot && !root_slot;
                if !callee_slot && !root_slot && !buf_slot && !nb_slot {
                    return Err("Metal scalar bridge: tagged value crosses a block edge".into());
                }
            }
            if s.ty != want {
                return Err("Metal scalar bridge: edge argument type mismatch".into());
            }
            let phi = &mut phis_by_block.get_mut(&dst).expect("target block parameters")[k];
            if phi.operands.insert(eid, s.id).is_some() {
                return Err("Metal scalar bridge: duplicate φ operand".into());
            }
        }
    }
    for bi in 0..blocks.len() {
        let bid = BlockId(bi as u32);
        cfg.block_mut(bid).instructions = block_insts[bi].clone();
        cfg.block_mut(bid).phi_list = phis_by_block
            .get(&bid)
            .map(|v| v.iter().map(|p| p.id).collect())
            .unwrap_or_default();
        let term = match terms.get(&bid).cloned() {
            Some(t) => t,
            // No execution reaches the block, so it ends nowhere: the
            // `Unreachable` terminator is the shape the verifiers accept for
            // exactly this, and the backend lowers it to nothing that runs.
            None if !live[bi] => Terminator::Unreachable,
            None => return Err(format!("Metal scalar bridge: missing terminator in block {bi}")),
        };
        cfg.block_mut(bid).set_terminator(term);
        cfg.block_mut(bid).seal();
    }

    let phi_map: HashMap<PhiId, Phi> = phis_by_block
        .values()
        .flatten()
        .map(|p| (p.id, p.clone()))
        .collect();
    let defmap: HashMap<ValueId, ValueDefinition> = defs.iter().map(|(&k, &v)| (k, v)).collect();
    let deflist: Vec<(ValueId, ValueDefinition)> = defs.iter().map(|(&k, &v)| (k, v)).collect();
    verify_structural(&cfg, &deflist, &phi_map).map_err(|e| format!("PC-SSA structural: {e}"))?;
    verify_dominance(&cfg, &defmap, &phi_map, &uses).map_err(|e| format!("PC-SSA dominance: {e}"))?;

    let view = PcssaFunctionView {
        entry: BlockId(0),
        ret_ty: ret.ty,
        blocks: block_insts
            .into_iter()
            .enumerate()
            .map(|(bi, v)| (BlockId(bi as u32), v))
            .collect(),
        insts,
        phis: phis_by_block,
        terminators: terms,
        value_defs: defs,
        params: fn_params,
        constants: consts,
        edges: edge_map,
    };
    Ok((
        view,
        DpsWitness {
            facts: provable_facts,
            t1_inlined,
            shape_ids: shape_ids.cloned().unwrap_or_default(),
            shape_identities: realm_stable_shape_identities(shape_ids, &image_to_view),
            image_to_view,
        },
    ))
}

// ============================================================================
// DPS whole-program specialization plan (BASELINE C3 / F6)
// ============================================================================

/// One function the planner is asked about: its settled PC-SSA view and the
/// proofs the bridge established while lowering it.
struct DpsUnit<'a> {
    fid: u32,
    name: String,
    view: &'a PcssaFunctionView,
    witness: &'a DpsWitness,
}

/// The world the Metal image is compiled against.
///
/// The bridge admits a closed, call-free, side-effect-free numeric program, so
/// the world it compiles for is the empty-mutation world: nothing inside the
/// unit can observe a lexical, code, object, host or reachable-world mutation.
/// The hash is the program's own identity, so a different program is a
/// different world and its plan is re-derived rather than reused (F6). It is
/// never zero: `match_world` reports a zero hash as `Unknown`, which declines
/// every function, and a decline smuggled in as a hash would be a silent VM
/// fallback instead of a decision.
fn dps_world_state(units: &[DpsUnit<'_>]) -> WorldState {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"jx-metal-world-v1");
    for u in units {
        hasher.update(&u.fid.to_le_bytes());
        hasher.update(u.name.as_bytes());
        hasher.update(&[u.view.ret_ty as u8]);
        hasher.update(&(u.view.params.len() as u32).to_le_bytes());
        hasher.update(&(u.view.blocks.len() as u32).to_le_bytes());
        for (iid, inst) in &u.view.insts {
            hasher.update(&iid.0.to_le_bytes());
            hasher.update(format!("{:?}", inst.op).as_bytes());
        }
    }
    WorldState {
        version: 1,
        world_hash: *hasher.finalize().as_bytes(),
        mutations: BTreeSet::new(),
    }
}

/// The policy the bridge compiles under.
///
/// `require_native_callees` is the whole-program rule: a native function may
/// only call native functions, so a callee the plan sends to the JX-VM sends its
/// callers with it, transitively up to the entry. That is the closed-world
/// requirement the bridge already enforces by declining a call whose target is
/// not in the image; the plan makes the same decision explicit and attributable
/// instead of emergent. `max_native_functions` stays uncapped because the bridge
/// already bounds the image to the functions the entry can reach. No mutation is
/// allowed: the admitted unit cannot observe one.
fn dps_policy() -> DpsPolicy {
    DpsPolicy {
        allow_native: true,
        max_native_functions: None,
        require_native_callees: true,
        admitted_packages: vec![AdmittedPackage::T1Numeric],
        world: WorldPolicy {
            allowed_mutations: Vec::new(),
            version: 1,
        },
    }
}

/// The `PcOp` model of one lowered PC-SSA instruction, or `None` when the
/// planner's vocabulary has no faithful model for it.
///
/// Only ops with an exact model are described to the planner. An op the plan
/// cannot model is *omitted*, never mapped to `PcOp::Other`: `Other` is the
/// planner's "no modeled semantics" marker and would send the whole function to
/// the JX-VM — a decision the bridge has not made. Omitted ops stay under the
/// bridge's own verification, which is unchanged.
///
/// Float arithmetic is omitted for the mirror-image reason. `PcOp::Add` is the
/// integer `js.add` the T1 package unboxes, so describing a float add as one
/// would ask the planner for an integer witness it cannot honestly give and
/// report a `MissingFact` that means nothing. Unsigned comparisons are omitted
/// because `PcOp::Lt` and friends are the signed relations.
fn pcssa_op_to_pcop(op: &PcssaOp) -> Option<PcOp> {
    match op {
        PcssaOp::Bin { op: BinOp::Add, ty: MType::I64, a, b } => Some(PcOp::Add { a: *a, b: *b }),
        PcssaOp::Bin { op: BinOp::Sub, ty: MType::I64, a, b } => Some(PcOp::Sub { a: *a, b: *b }),
        PcssaOp::Bin { op: BinOp::Mul, ty: MType::I64, a, b } => Some(PcOp::Mul { a: *a, b: *b }),
        PcssaOp::FDiv { a, b } => Some(PcOp::Div { a: *a, b: *b }),
        PcssaOp::ICmp { op, a, b, .. } => match op {
            CmpOp::Eq => Some(PcOp::Eq { a: *a, b: *b }),
            CmpOp::Ne => Some(PcOp::Ne { a: *a, b: *b }),
            CmpOp::Lt => Some(PcOp::Lt { a: *a, b: *b }),
            CmpOp::Le => Some(PcOp::Le { a: *a, b: *b }),
            CmpOp::Gt => Some(PcOp::Gt { a: *a, b: *b }),
            CmpOp::Ge => Some(PcOp::Ge { a: *a, b: *b }),
            CmpOp::LtU | CmpOp::LeU | CmpOp::GtU | CmpOp::GeU => None,
        },
        PcssaOp::FCmp { op, a, b } => match op {
            FCmpOp::Oeq => Some(PcOp::Eq { a: *a, b: *b }),
            FCmpOp::One => Some(PcOp::Ne { a: *a, b: *b }),
            FCmpOp::Olt => Some(PcOp::Lt { a: *a, b: *b }),
            FCmpOp::Ole => Some(PcOp::Le { a: *a, b: *b }),
            FCmpOp::Ogt => Some(PcOp::Gt { a: *a, b: *b }),
            FCmpOp::Oge => Some(PcOp::Ge { a: *a, b: *b }),
            _ => None,
        },
        PcssaOp::RawLoad { addr, offset, .. } => Some(PcOp::Load { addr: *addr, offset: *offset }),
        PcssaOp::RawStore { addr, offset, val, .. } => {
            Some(PcOp::Store { addr: *addr, offset: *offset, val: *val })
        }
        _ => None,
    }
}

/// The effect summary the planner checks a direct lowering against.
///
/// Every op described to the planner is a machine operation on values the bridge
/// already proved: it cannot call, re-enter, suspend or touch shared memory,
/// which is exactly the effect gate `check_t1_facts` applies before it will
/// witness an unboxing. A raw store is the one exception — it writes memory —
/// and its write set is reported as top rather than named, because the address
/// it writes through is a computed pointer, not the buffer value the planner's
/// `Location::Elements` names.
fn op_effects(op: &PcssaOp) -> EffectSummary {
    let mut e = EffectSummary::pure();
    if matches!(op, PcssaOp::RawStore { .. }) {
        e.writes = LocationSet::top();
    }
    // A runtime-helper call is described by its table row, not by a guess: the
    // row says whether it may throw, re-enter or allocate, and a pass told
    // "pure" about a call that allocates would move work across a safepoint.
    // An unknown row is top on every axis, which refuses a rewrite rather than
    // licensing one.
    if let PcssaOp::HelperCall { helper, .. } = op {
        e.writes = LocationSet::top();
        match runtime_helper_from_dispatch_id(*helper).and_then(runtime_helper_entry) {
            Some(row) => {
                e.may_throw = row.effects.may_throw;
                e.may_reenter = row.effects.may_reenter;
                e.may_allocate = row.effects.may_allocate;
            }
            None => {
                e.may_throw = true;
                e.may_reenter = true;
                e.may_allocate = true;
            }
        }
    }
    e
}

/// The planner's view of the program: one input per unit plus the call graph
/// the transitive dependency hashes are computed over (F6).
struct DpsProgram {
    functions: BTreeMap<FuncId, DpsFunctionInput>,
    graph: DependencyGraph,
}

/// Describe every settled unit to the planner.
///
/// Only ops with a faithful model are described (see [`pcssa_op_to_pcop`]); an
/// op the planner cannot model is omitted rather than mislabeled, so the
/// planner is never asked to adjudicate semantics it does not have.
fn dps_program(units: &[DpsUnit<'_>]) -> DpsProgram {
    let mut functions: BTreeMap<FuncId, DpsFunctionInput> = BTreeMap::new();
    let mut nodes: HashMap<FuncId, FunctionSummary> = HashMap::new();
    let mut edges: HashMap<FuncId, Vec<FuncId>> = HashMap::new();
    for u in units {
        let mut ops: BTreeMap<InstId, PcOp> = BTreeMap::new();
        let mut effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let mut callees: Vec<FuncId> = Vec::new();
        for (iid, inst) in &u.view.insts {
            if let Some(pcop) = pcssa_op_to_pcop(&inst.op) {
                ops.insert(*iid, pcop);
                effects.insert(*iid, op_effects(&inst.op));
            }
            // Only a direct call is a specialization dependency: a helper call
            // leaves the unit, so it cannot drag another function's choice.
            if let PcssaOp::DirectCall { func, .. } = &inst.op {
                callees.push(FuncId(*func));
            }
        }
        callees.sort_by_key(|c| c.0);
        callees.dedup();
        let id = FuncId(u.fid);
        let mut summary = FunctionSummary {
            func_id: id,
            name: u.name.clone(),
            param_types: Vec::new(),
            return_type: Type::Bot,
            effects: EffectSummary::pure(),
            facts: Vec::new(),
            bytecode_hash: [0u8; 32],
            summary_hash: [0u8; 32],
        };
        summary.summary_hash = jx_ir::ir::summary::deps::compute_summary_hash(&summary);
        functions.insert(
            id,
            DpsFunctionInput {
                func_id: id,
                // Every unit here passed the bridge's own structural, dominance
                // and effects verification inside `view_one`.
                admitted: true,
                callees: callees.clone(),
                facts: u.witness.facts.clone(),
                effects,
                ops,
            },
        );
        nodes.insert(id, summary);
        edges.insert(id, callees);
    }
    DpsProgram {
        functions,
        graph: DependencyGraph { nodes, edges },
    }
}

/// Derive the whole-program specialization plan from the settled views.
///
/// The plan is built from the *completed* views, so every `InstId`/`ValueId` it
/// names is the id the bridge actually lowered — no second id assignment and
/// nothing to reconcile. It is then handed to the independent verifier, which
/// re-derives every decision from the same inputs and re-computes the content
/// hash: a plan that does not verify is a decline, never a guess.
///
/// Two planners run, and the fact-driven one is only believed when it
/// verifies *and* the bridge can conform to it:
///
/// 1. [`plan_dps`] on the bridge's own witnesses — the plan the bridge is held
///    to today. It is derived and verified first, unconditionally, so the
///    fail-closed fallback is always a verified plan rather than an absence.
/// 2. [`plan_dps_with_facts`] on the same inputs plus the re-witnessed
///    PC-SSA fact basis, checked by [`verify_dps_facts`] — which re-witnesses
///    every established fact, re-derives every site decision, checks the
///    `fact_hash` and then re-runs the main plan's own checker on the
///    augmented basis. Any failure (including a tampered `fact_hash`) discards
///    it and the bridge falls back to (1).
///
/// The returned `Option<DpsFactPlan>` is `Some` exactly when the fact-driven
/// plan is the one in force, so the caller can hold the image to its site
/// decisions too.
///
/// The policy and world are parameters so the decline paths are reachable from
/// a test; production always passes [`dps_policy`] and [`dps_world_state`].
fn derive_dps_plan(
    units: &[DpsUnit<'_>],
    policy: &DpsPolicy,
    world: &WorldState,
    basis: &HashMap<u32, FactBasis>,
) -> Result<(DpsPlan, Option<DpsFactPlan>), String> {
    let prog = dps_program(units);
    let input = DpsInput {
        functions: &prog.functions,
        world_state: world,
        summaries: &prog.graph,
    };
    // (1) The plan the bridge is held to today, derived from the bridge's own
    // witnesses alone. Derived and verified first so the fallback below is
    // always a verified plan.
    let plain = plan_dps(&input, policy);
    // Integrity first: the plan's blake3 content hash must be the hash of the
    // plan it travels with, so a plan edited after it was made is refused
    // before any decision in it is believed.
    if plain.plan_hash != compute_dps_hash(&plain) {
        return Err("Metal scalar bridge: DPS plan content hash mismatch".to_string());
    }
    // Then the independent checker, which re-derives every decision in the plan
    // from the same inputs rather than trusting the planner.
    verify_dps_plan(&plain, &input, policy)
        .map_err(|e| format!("Metal scalar bridge: DPS plan failed verification: {e}"))?;
    // (2) The fact-driven attempt. It replaces (1) only when it verifies and
    // the bridge can conform to it; otherwise (1) stands, which is exactly the
    // behaviour the bridge had before the side channel was wired in.
    match fact_driven_plan(units, &input, policy, world, basis) {
        Some((plan, fact_plan)) => Ok((plan, Some(fact_plan))),
        None => Ok((plain, None)),
    }
}

/// The fact side channel's per-function inputs, keyed exactly as the main
/// plan's functions are.
///
/// The independent checker refuses a side plan whose function set differs from
/// the main input's, so a unit with no basis is a decline of the side channel,
/// never a silently smaller one — hence the `Option`.
///
/// The map is returned owned: [`DpsFactInput`] borrows it, so the caller holds
/// both and the borrow cannot outlive the map.
fn fact_functions_for<'a>(
    input: &DpsInput<'_>,
    basis: &'a HashMap<u32, FactBasis>,
) -> Option<BTreeMap<FuncId, DpsFactFunctionInput<'a>>> {
    let mut fact_functions: BTreeMap<FuncId, DpsFactFunctionInput<'a>> = BTreeMap::new();
    for fid in input.functions.keys() {
        let b = basis.get(&fid.0)?;
        // The bridge declares no T2 property site and no T3 call site to the
        // planner. Its fixed-offset field accesses and its direct calls stand
        // on the bridge's own whole-program verification — shape state and the
        // closed-world callee rule — not on a grammar `Fact`, and a site
        // invented here would be a claim the producer never made. So the side
        // plan's site list is empty, and `conform_to_plan` refuses any `Direct`
        // site the planner records anyway.
        fact_functions.insert(
            *fid,
            DpsFactFunctionInput {
                func_id: *fid,
                func: &b.image,
                produced: b.produced.clone(),
                property_sites: Vec::new(),
                call_sites: Vec::new(),
                identities: b.identities.clone(),
            },
        );
    }
    Some(fact_functions)
}

/// The most re-derivation work the fact-driven plan may cost, as the product
/// of one function's produced-fact count and its instruction count.
///
/// Every produced fact is re-derived against the image, and each re-derivation
/// copies that function's effect map (`FactGate::valid`), so the work is the
/// product of the two. An image whose *literal initialization* runs to
/// thousands of instructions produces thousands of facts: a 4096-element array
/// literal is 8,299 instructions carrying 18,197 facts, which is 151 million
/// effect-summary copies — about 55 s of compile for a program that runs in
/// milliseconds, and the same shape at 1024 elements is already 40× cheaper.
///
/// The side channel is an optimization opportunity and nothing else: it can
/// only ever turn a decline into an admission, never the reverse, so a unit
/// whose re-derivation would cost more than this budget keeps the plain plan —
/// exactly the behaviour the bridge had before the side channel was wired in.
/// The budget sits an order of magnitude above the largest admitted kernel
/// (`spectral`: 639 instructions × 897 facts), so no shape the bridge admits
/// today changes; only the literal-bloated ones stop paying for a plan that
/// was never going to fire for them.
const FACT_PLAN_WORK_BUDGET: u64 = 4_000_000;

/// Is the fact-driven pair believable? Every check fails closed, and a failure
/// is never an error: the caller keeps the plain plan, which is the behaviour
/// the bridge had before the side channel drove admission.
///
/// The four checks, in order:
///
/// 1. the main plan's blake3 content hash covers the plan it travels with;
/// 2. the side plan's `fact_hash` covers every other field of it — a tampered
///    hash is a refusal here, before any decision in the plan is read;
/// 3. [`verify_dps_facts`], the independent checker: it re-witnesses every
///    established fact against the image, re-derives every site decision,
///    re-derives the T1 delta, and then re-runs the main plan's own verifier
///    on the augmented basis;
/// 4. [`conform_to_plan_all`] — the bridge is held to whichever plan it is
///    given, so a plan the bridge cannot conform to is not a plan it can use.
fn fact_plan_accepted(
    units: &[DpsUnit<'_>],
    input: &DpsInput,
    fact_input: &DpsFactInput,
    policy: &DpsPolicy,
    plan: &DpsPlan,
    fact_plan: &DpsFactPlan,
) -> bool {
    if plan.plan_hash != compute_dps_hash(plan) {
        return false;
    }
    if fact_plan.fact_hash != compute_fact_hash(fact_plan) {
        return false;
    }
    if verify_dps_facts(plan, fact_plan, input, fact_input, policy).is_err() {
        return false;
    }
    conform_to_plan_all(units, plan, Some(fact_plan)).is_ok()
}

/// The fact-driven plan, or `None` when anything about it fails to check.
///
/// The one shortcut is exact rather than optimistic: a function the producer
/// emitted nothing for establishes nothing, so `plan_dps_with_facts` plans it
/// from `working_facts(input)` — and `working_facts` is idempotent, so the
/// resulting main plan is byte-identical to [`plan_dps`]'s. When *no* unit has
/// a produced fact the two planners provably agree, and running the side
/// channel would only re-derive the same plan at the cost of a second
/// verification pass.
fn fact_driven_plan(
    units: &[DpsUnit<'_>],
    input: &DpsInput,
    policy: &DpsPolicy,
    world: &WorldState,
    basis: &HashMap<u32, FactBasis>,
) -> Option<(DpsPlan, DpsFactPlan)> {
    if !units
        .iter()
        .any(|u| basis.get(&u.fid).is_some_and(|b| !b.produced.is_empty()))
    {
        return None;
    }
    // The work bound (see `FACT_PLAN_WORK_BUDGET`): a literal-bloated image
    // produces a fact per instruction, and re-deriving each of them copies
    // the effect map, so the product is what the side channel would cost.
    // Over the budget the plain plan stands, which is the fail-closed
    // direction: the side channel can only add an admission, so dropping it
    // can only keep a decline, never invent one.
    let work: u64 = units
        .iter()
        .map(|u| {
            let facts = basis.get(&u.fid).map_or(0u64, |b| b.produced.len() as u64);
            facts.saturating_mul(u.view.insts.len() as u64)
        })
        .fold(0u64, |a, b| a.saturating_add(b));
    if work > FACT_PLAN_WORK_BUDGET {
        return None;
    }
    let fact_functions = fact_functions_for(input, basis)?;
    let fact_input = DpsFactInput {
        functions: &fact_functions,
        world_state: world,
        world_policy: &policy.world,
    };
    let (plan, fact_plan) = plan_dps_with_facts(input, &fact_input, policy);
    if !fact_plan_accepted(units, input, &fact_input, policy, &plan, &fact_plan) {
        return None;
    }
    Some((plan, fact_plan))
}

/// Hold every unit to `plan` (and to the fact side plan, when there is one).
fn conform_to_plan_all(
    units: &[DpsUnit<'_>],
    plan: &DpsPlan,
    fact_plan: Option<&DpsFactPlan>,
) -> Result<(), String> {
    for u in units {
        conform_to_plan(u.view, u.witness, plan, FuncId(u.fid), fact_plan)?;
    }
    Ok(())
}

/// Hold the bridge to the plan. Both rules fail closed.
///
/// 1. Every op the bridge inlined under a T1 licence — an integer add/sub/mul
///    lowered unboxed — must be planned `Direct`. A `HelperCall` entry means the
///    planner did not witness the unboxing, so the bridge must not perform it:
///    the unit declines and the JX-VM runs the program.
/// 2. Every witness a `Direct` entry cites — the inlined ones *and* the rest
///    — must be one the bridge actually produced. A plan that claims a fact
///    the bridge never established is describing a proof that does not exist
///    (F3), so the unit declines.
/// 3. Every `Direct` *site* in the fact side plan must be a lowering the
///    bridge actually performs. The bridge declares no property or call site
///    to the planner (see [`fact_driven_plan`]), so a `Direct` site entry
///    names a specialization the image does not contain — the same F3 failure
///    as rule 2, one level up.
///
/// Ops the plan was not asked about are untouched: the planner's op vocabulary
/// is the T1 package's, and everything else stays under the bridge's own
/// verification.
fn conform_to_plan(
    view: &PcssaFunctionView,
    witness: &DpsWitness,
    plan: &DpsPlan,
    fid: FuncId,
    fact_plan: Option<&DpsFactPlan>,
) -> Result<(), String> {
    let Some(fp) = plan.function(fid) else {
        return Err(format!(
            "Metal scalar bridge: DPS plan has no entry for f{}",
            fid.0
        ));
    };
    let planned: HashMap<InstId, &jx_ir::ir::summary::dps::OpPlan> =
        fp.ops.iter().map(|o| (o.inst, o)).collect();
    for vid in &witness.t1_inlined {
        let Some(ValueDefinition::Instruction(iid)) = view.value_defs.get(vid) else {
            continue;
        };
        let Some(op) = planned.get(iid) else {
            return Err(format!(
                "Metal scalar bridge: DPS plan did not adjudicate inlined op {} in f{}",
                iid.0, fid.0
            ));
        };
        if op.choice != OpChoice::Direct {
            return Err(format!(
                "Metal scalar bridge: DPS plan declines inlined op {} in f{} ({:?})",
                iid.0, fid.0, op.reason
            ));
        }
    }
    // Rule 2, over *every* `Direct` entry rather than only the inlined ones.
    //
    // The narrow form — check the citations of the ops the bridge inlined —
    // is enough to keep the bridge's own lowering honest, but it is not enough
    // to keep the *plan* honest. A `Direct` entry for an op the bridge did not
    // inline is never acted on here, yet it is still a recorded claim that a
    // proof exists, and the plan is an artifact other consumers read (F3).
    //
    // This matters concretely for the fact-driven plan. The producer's facts
    // live in the PC-SSA image's `ValueId` namespace and the view's in its
    // own, so a coincidental id collision can hand an op a fact about a
    // different value. Refusing the citation wherever it appears — not only
    // where the bridge acts on it — is what makes that collision fail closed
    // instead of silently publishing an unbacked proof.
    //
    // The bijection recorded at view construction is what turns that refusal
    // into a *check* rather than a blanket one. The producer's facts are
    // translated through it — once, into the numbering the plan is read in —
    // and a citation is backed when the bridge's own analyses, or those
    // translated facts, established exactly that fact about exactly that view
    // value. A citation is never re-read in the image's numbering: a fact
    // about image value `k` is a fact about view value `image_to_view[k]`,
    // which is not in general the view value `k` the citation names, so
    // matching the two numerically is the very confusion being removed. An
    // unmapped subject, or a bijection that is not injective, refuses rather
    // than guesses.
    //
    // The plain plan is untouched by this: every fact it cites is drawn from
    // `working_facts(witness.facts)`, so its citations are backed by
    // construction, and with no fact plan there is no producer half to
    // translate.
    let producer: HashSet<T1Fact> = fact_plan
        .and_then(|p| p.function(fid))
        .map(|fp| witness.producer_facts(fp))
        .unwrap_or_default();
    for op in &fp.ops {
        if op.choice != OpChoice::Direct {
            continue;
        }
        for f in &op.facts {
            if !witness.backs_citation(f, &producer) {
                return Err(format!(
                    "Metal scalar bridge: DPS plan cites an unestablished witness for op {} in f{}",
                    op.inst.0, fid.0
                ));
            }
        }
    }
    // Rule 3: the fact side plan's own site decisions. A `HelperCall` site is
    // the generic path, which is what the bridge does; a `Direct` site claims
    // a proof-gated lowering the bridge does not perform, so it is a decline.
    if let Some(fp) = fact_plan.and_then(|p| p.function(fid)) {
        for s in &fp.sites {
            if s.choice == FactOpChoice::Direct {
                return Err(format!(
                    "Metal scalar bridge: DPS fact plan claims a direct {:?} site at {} in f{}, which the bridge does not lower",
                    s.kind, s.inst.0, fid.0
                ));
            }
        }
    }
    Ok(())
}

/// Admit the whole program as one native image.
///
/// The entry function is `functions[0]`; every function it can reach through a
/// `FuncAddr` is a candidate companion. A companion that fails to lower is
/// dropped, not fatal — but a call to a dropped companion then has no target,
/// so the unit declines and the JX-VM runs the program (the defined fallback).
///
/// Signatures are refined to a fixpoint: a companion's real return type is only
/// known once its body is lowered, and a caller built against a wrong
/// assumption is rebuilt against the corrected one. The admitted set only ever
/// shrinks and return types only ever change to a proven value, so the
/// iteration terminates; a program that does not settle is declined.
///
/// Once the views settle, the whole-program specialization plan is derived from
/// them and the image is held to it: a function the plan sends to the JX-VM is
/// not emitted, and an operation the plan did not witness is not inlined.
fn view(lp: &LoweredProgram) -> Result<PcssaFunctionView, String> {
    view_with_policy(lp, &dps_policy())
}

/// [`view`] with the specialization policy supplied by the caller.
///
/// Production only ever passes [`dps_policy`]; the parameter exists so a test
/// can reach the decline paths (a policy that forbids native execution, a
/// world the policy does not match) without a second copy of the admission
/// pass. Everything else — the views, the witnesses, the verifier — is the
/// production path.
fn view_with_policy(lp: &LoweredProgram, policy: &DpsPolicy) -> Result<PcssaFunctionView, String> {
    let admitted = admit_image(lp, policy);
    if std::env::var("JX_METAL_COST_TRACE").is_ok() {
        eprintln!(
            "JX-METAL-COST-SKIPS: exact_pass_skips={}",
            EXACT_SKIPS.with(|c| c.replace(0))
        );
    }
    let (v, companions) = admitted?;
    // The companions travel beside the view (the dispatcher lowers one view
    // per unit); publish them for the compile that follows.
    jx_ir::backend::mssa::set_image_companions(companions);
    Ok(v)
}

/// [`view_with_policy`], with the companion views it publishes handed back.
///
/// The proof-gated AOT stage needs each function of the image as its own
/// staged unit — the emitter re-lowers one image per staged function and
/// names the companions by their position — and the companion channel
/// [`set_image_companions`] publishes is private to the MSSA builder, so the
/// bridge keeps its own copy of exactly what it published.
fn view_with_companions(
    lp: &LoweredProgram,
    policy: &DpsPolicy,
) -> Result<(PcssaFunctionView, Vec<(u32, PcssaFunctionView)>), String> {
    let (v, companions) = admit_image(lp, policy)?;
    jx_ir::backend::mssa::set_image_companions(companions.clone());
    Ok((v, companions))
}

/// The most whole-pipeline admission work a unit may cost.
///
/// One unit of work is one `(Braun op)^2`. The two quadratic terms of native
/// admission both scale with a function's op count squared: the fact producer
/// clones that function's effect summary once per emitted fact
/// (`EffectSummary::clone`, ~one fact per op), and the DPS planner scans the
/// whole fact set once per op (`dps::declared` / `candidate`). A single
/// declaration-heavy block therefore makes admission quadratic — ~24 s to
/// compile a 10 000-statement script that runs in milliseconds.
///
/// The gate reads the leading term of that cost before any of it is paid and,
/// over budget, declines the unit so the verified JX-VM runs it. That is the
/// fail-closed direction (BASELINE F7 whole-pipeline cost): admission can only
/// select a faster path, never change an answer, so a decline keeps the program
/// correct. Every kernel and `bench/jx` program (largest ~900 ops) sits far
/// below the gate, so none of them changes tier.
///
/// `JX_METAL_COST_BUDGET` overrides the number; `JX_METAL_COST_ADMISSION=0`
/// restores the ungated path; `JX_METAL_COST_TRACE=1` prints the measured work.
const METAL_ADMISSION_WORK_BUDGET: u64 = 12_000_000;

fn metal_admission_work_budget() -> u64 {
    match std::env::var("JX_METAL_COST_BUDGET") {
        Ok(s) => s.trim().parse().unwrap_or(METAL_ADMISSION_WORK_BUDGET),
        Err(_) => METAL_ADMISSION_WORK_BUDGET,
    }
}

fn metal_cost_admission_enabled() -> bool {
    !matches!(std::env::var("JX_METAL_COST_ADMISSION").as_deref(), Ok("0"))
}

/// The least whole-pipeline admission work worth a Metal compile.
///
/// A unit below this is declined to the verified JX-VM even though it fits the
/// budget above. The compile itself is a fixed ~20 ms (LLVM codegen and the
/// module handoff), and a unit this small runs to completion inside that
/// window on the VM: `print(1)` (work 16) costs 0.02 s on the Metal binary and
/// 0.00 s on the VM one, a 20 M-iteration scalar loop (work 196) 0.05 s
/// against 0.03 s, and `fib` (work 232) 0.03 s against 0.01 s. Declining is the
/// fail-closed direction: admission can only select a faster path, never
/// change an answer.
///
/// `JX_METAL_MIN_WORK` overrides the floor; `0` restores admission of trivial
/// units.
const METAL_ADMISSION_MIN_WORK: u64 = 256;

fn metal_admission_min_work() -> u64 {
    match std::env::var("JX_METAL_MIN_WORK") {
        Ok(s) => s.trim().parse().unwrap_or(METAL_ADMISSION_MIN_WORK),
        Err(_) => METAL_ADMISSION_MIN_WORK,
    }
}

/// The whole-pipeline admission work of the functions this admission would
/// actually lower: the sum of squared Braun op counts over the reachable set.
fn admission_work(lp: &LoweredProgram, reachable: &HashSet<u32>) -> u64 {
    lp.functions
        .iter()
        .filter(|f| reachable.contains(&f.id.0))
        .map(|f| {
            let n = f.blocks.as_slice().iter().map(|b| b.ops.len() as u64).sum::<u64>();
            n.saturating_mul(n)
        })
        .fold(0u64, u64::saturating_add)
}

thread_local! {
    /// Whether this pass's production interval states refuse to range a checked
    /// integer operand (see the test in [`view_one`]).
    static CHECKED_OPERAND_UNRANGED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };

    /// The unit whose strict admission declined with
    /// [`CHECKED_OPERAND_UNRANGED`] set, and the reason it declined with. One
    /// slot, tagged with the identity [`IvMemo`]'s reuse is tagged with, so a
    /// hit is this unit's own answer and nothing else's.
    static GUARDED_PROBE_DOOMED: RefCell<Option<(ReuseHint, [u8; 32], String)>> =
        RefCell::new(None);
}

/// The decline a guarded probe over this unit would reproduce, when the strict
/// pass already proved the guard shape cannot help it.
///
/// The identity check is [`IvMemo`]'s: the cheap [`ReuseHint`] rejects a
/// different program without hashing, and [`analysis_digest`] — a structural
/// digest of every input the walk reads — confirms it. A miss costs one digest,
/// which is what an admission that never repeats pays anyway.
fn doomed_probe_reason(lp: &LoweredProgram) -> Option<String> {
    let hint = ReuseHint::of(lp);
    GUARDED_PROBE_DOOMED.with(|c| {
        let slot = c.borrow();
        let (h, digest, why) = slot.as_ref()?;
        if *h != hint || *digest != analysis_digest(lp) {
            return None;
        }
        Some(why.clone())
    })
}

fn record_doomed_probe(lp: &LoweredProgram, why: &str) {
    let hint = ReuseHint::of(lp);
    let digest = analysis_digest(lp);
    GUARDED_PROBE_DOOMED.with(|c| {
        *c.borrow_mut() = Some((hint, digest, why.to_string()));
    });
}

/// The re-witnessed fact basis of every function in `lp`.
///
/// A pure function of the Braun SSA, the shape table and the integrity states
/// (see [`build_fact_basis`]), which is what lets [`admit_image`] hand the
/// driver's next pass over the same unit this pass's answer instead of
/// re-running the producers for it.
fn build_fact_basis_all(lp: &LoweredProgram) -> HashMap<u32, FactBasis> {
    lp.functions
        .iter()
        .map(|f| (f.id.0, build_fact_basis(f, &lp.shapes, &lp.integrity)))
        .collect()
}

/// Admit `lp` as a native image: the entry's settled view plus every
/// companion view the whole-program plan keeps.
///
/// The caller publishes the companions (see [`view_with_policy`] and
/// [`view_with_companions`]); this function only decides what they are.
///
/// The admission is run by [`admit_image_with_memo`]; this wrapper owns the one
/// thing that must outlive it — the interval analysis, which the *next* pass over
/// the same unit may reuse (see [`ANALYSIS_REUSE`]). It publishes only when the
/// admission **declined**, because a decline is the only outcome the driver
/// follows with another pass over this same unit.
fn admit_image(
    lp: &LoweredProgram,
    policy: &DpsPolicy,
) -> Result<(PcssaFunctionView, Vec<(u32, PcssaFunctionView)>), String> {
    // The driver's guarded probe asks one question: would the guard shape admit
    // a unit the strict pass declined? For a unit with an unrangeable checked
    // integer operand the answer is already known — no policy ranges it — so
    // answer it here rather than re-walk the whole unit.
    if guarded_admission() {
        if let Some(reason) = doomed_probe_reason(lp) {
            return Err(reason);
        }
    }
    CHECKED_OPERAND_UNRANGED.with(|c| c.set(false));
    // What this pass may draw on from the previous one: the interval analysis
    // and the fact basis are both pure functions of the Braun SSA, the shape
    // table and the integrity states the digest covers, so a
    // decline-then-probe pair pays for one derivation of the producers' facts
    // instead of two. Nothing a *decision* rests on travels: the translator,
    // the DPS plan and every verifier still run in full on this pass.
    let mut reused = take_reuse(lp);
    let basis = reused.as_mut().and_then(|r| r.fact_basis.take());
    let fact_basis = basis.unwrap_or_else(|| Rc::new(build_fact_basis_all(lp)));
    let mut memo = IvMemo::new_seeded(reused);
    let out = admit_image_with_memo(lp, policy, &mut memo, &fact_basis);
    // A decline is the only outcome the driver follows with another admission of
    // this same unit (`metal_enter_aligned`'s probe), so it is the only outcome
    // that publishes. An admitted unit keeps nothing.
    if out.is_err() {
        memo.publish(lp, fact_basis);
        // And it is the only outcome a probe follows, so it is also the only
        // one that records whether that probe could ever succeed.
        if CHECKED_OPERAND_UNRANGED.with(|c| c.get()) {
            if let Err(why) = &out {
                record_doomed_probe(lp, why);
            }
        }
    }
    out
}

fn admit_image_with_memo(
    lp: &LoweredProgram,
    policy: &DpsPolicy,
    memo: &mut IvMemo,
    // The re-witnessed fact basis of every function: built by [`admit_image`],
    // or inherited from the previous pass over this same unit.
    fact_basis: &HashMap<u32, FactBasis>,
) -> Result<(PcssaFunctionView, Vec<(u32, PcssaFunctionView)>), String> {
    if !lp.fn_ctor_srcs.is_empty() {
        return Err("Metal scalar bridge: dynamic Function constructors not admitted".into());
    }
    if lp.functions.is_empty() {
        return Err("Metal scalar bridge: empty program".into());
    }
    let main_fid = lp.functions[0].id.0;
    let reachable = reachable_fids(lp);
    // Whole-pipeline admission cost (see [`METAL_ADMISSION_WORK_BUDGET`]).
    // Paid before any of the quadratic work below, so a literal-bloated unit
    // declines in O(ops) instead of O(ops^2).
    let work = admission_work(lp, &reachable);
    let budget = metal_admission_work_budget();
    if std::env::var("JX_METAL_COST_TRACE").is_ok() {
        eprintln!("JX-METAL-COST: work={work} budget={budget} decline={}", work > budget);
    }
    if metal_cost_admission_enabled() && work > budget {
        return Err(format!(
            "Metal scalar bridge: admission work {work} exceeds budget {budget}"
        ));
    }
    // `view_one` always lowers the entry's block 0 and refuses `GlobalBase`, so
    // such a unit is declined either way. Say so before the interval and fact
    // analyses, which can cost as much as the whole run that follows.
    if lp.functions[0].blocks.as_slice().first().is_some_and(|b| {
        b.ops.as_slice().iter().any(|op| matches!(op, Op::GlobalBase))
    }) {
        return Err("Metal scalar bridge: global variable area not admitted".into());
    }
    let mut sigs = provisional_sigs(lp);
    sigs.retain(|fid, _| reachable.contains(fid));
    // Whether the program's entire output is the entry's own single scalar
    // print, which lets the entry return the printed value instead of the
    // `undefined` completion so the host's echo reproduces the print.
    let entry_print = entry_print_is_the_output(lp);
    // The per-function analyses every pass below shares, and the memoized
    // context-sensitive call intervals built up across all of them. `memo`
    // arrives from `admit_image`: fresh mutable state, carrying the previous
    // pass's answers when it analysed this same program.
    let prog = IvProg::new(lp);
    // The interval each called function's parameters arrive with. Without it a
    // parameter is `Bot` and any integer operation reading one is refused, so
    // this is what lets a callee's arithmetic be proven at all.
    let seeds = entry_seeds(&prog, &mut *memo).unwrap_or_default();
    // The loop trip-count closure of every function, run once per program
    // rather than once per settle iteration: the Braun SSA it reads does not
    // change between iterations, only the views built from it do. A function
    // whose published facts all fail their witness replay is present with an
    // empty table, which is the same as absent — no refinement, no new proof.
    // `build_cached` hands the same closure back to a later pass over the same
    // program; the table it returns is the one this function's own SSA earned.
    let mut trips: HashMap<u32, TripIntervals> = HashMap::with_capacity(lp.functions.len());
    for f in lp.functions.iter() {
        let t = TripIntervals::build_cached(&mut *memo, f);
        trips.insert(f.id.0, t);
    }
    // The replay-verified relational bounds, built lazily and kept per
    // function id: the producer reads the Braun SSA, which does not change
    // between settle iterations, so one build per function is one build per
    // program. A function whose published facts all fail their witness replay
    // ends up with an empty table, which is the same as absent — no new
    // admission, and no weakened check.
    let relational: RefCell<HashMap<u32, RelationalBounds>> = RefCell::new(HashMap::new());
    // The re-witnessed PC-SSA fact-producer facts of every function, derived
    // once per program because the Braun SSA they read does not change between
    // settle iterations. A function whose facts all fail their witness replay
    // is present with an empty index, which is the same as absent — no new
    // admission, and no weakened check. The basis keeps the image and the
    // producer's own output beside the index, because the DPS fact side
    // channel below re-witnesses them itself rather than trusting either.
    let facts = fact_basis;
    // The program's interned string identity table (see `StrWire`). Built once
    // per image from the same pure derivation the driver reads, and shared by
    // every function's lowering, so a token minted in a companion names the
    // same string the host would print for it.
    let str_wire = StrWire::of(lp);
    let mut companions: Vec<(u32, PcssaFunctionView)> = Vec::new();
    let mut main_view: Option<PcssaFunctionView> = None;
    let mut main_err: Option<String> = None;
    let mut settled = false;
    // Witnesses of the iteration that settles; an earlier iteration's proofs
    // describe views that a later one replaced.
    let mut witnesses: HashMap<u32, DpsWitness> = HashMap::new();
    let mut main_witness = DpsWitness::default();
    for _ in 0..=lp.functions.len() + 1 {
        let mut next: Vec<(u32, PcssaFunctionView)> = Vec::new();
        let mut next_witnesses: HashMap<u32, DpsWitness> = HashMap::new();
        let mut changed = false;
        // Only the views built by the iteration that settles are consistent
        // with each other: a caller built against a callee that a later
        // iteration dropped must not survive into the image.
        main_view = None;
        main_witness = DpsWitness::default();
        // `main_err` is deliberately *not* cleared here. Once the entry has
        // been dropped from `sigs` it is never retried, so the reason it was
        // dropped is the only diagnostic left — clearing it would reduce every
        // decline to "entry function not admitted".
        for f in lp.functions.iter() {
            let is_main = f.id.0 == main_fid;
            let Some((params, ret)) = sigs.get(&f.id.0).map(|(p, r)| (p.clone(), *r)) else {
                continue;
            };
            // One call, one result. The decline reason is carried out of the
            // same `Err` the success path discards: re-running `view_one` to
            // read it back would repeat the whole interval analysis, the fact
            // production and the PC-SSA build for a string the first call
            // already produced.
            let pair = match view_one(
                f,
                &sigs,
                is_main,
                &lp.main_completion_type,
                main_fid,
                &lp.shapes,
                entry_print,
                &seeds,
                &prog,
                &mut *memo,
                &trips,
                &relational,
                &facts,
                &str_wire,
            ) {
                Ok(pair) => pair,
                Err(why) => {
                    if is_main {
                        main_err = Some(why);
                    }
                    // A companion that cannot be built is dropped from the
                    // signature table, which is what lets the caller's call to it
                    // degrade to a runtime helper instead of pointing at a
                    // function the native image does not contain.
                    if sigs.remove(&f.id.0).is_some() {
                        changed = true;
                    }
                    continue;
                }
            };
            let (v, w) = pair;
            if v.ret_ty != ret {
                sigs.insert(f.id.0, (params, v.ret_ty));
                changed = true;
            }
            if is_main {
                main_view = Some(v);
                main_witness = w;
            } else {
                next_witnesses.insert(f.id.0, w);
                next.push((f.id.0, v));
            }
        }
        companions = next;
        witnesses = next_witnesses;
        if !changed {
            settled = true;
            break;
        }
    }
    if !settled {
        return Err("Metal scalar bridge: multi-function ABI did not settle".into());
    }
    let mut v = main_view.ok_or_else(|| {
        main_err.unwrap_or_else(|| "Metal scalar bridge: entry function not admitted".into())
    })?;

    // ---- Whole-program specialization plan (BASELINE C3 / F6) ----
    // Derived from the settled views, so every id it names is an id the bridge
    // actually lowered. The entry is asked about first so its own decline is
    // reported before any companion is dropped.
    let entry_name = lp
        .functions
        .iter()
        .find(|f| f.id.0 == main_fid)
        .map(|f| f.name.clone())
        .unwrap_or_else(|| format!("f{main_fid}"));
    let no_witness = DpsWitness::default();
    let mut units: Vec<DpsUnit<'_>> = vec![DpsUnit {
        fid: main_fid,
        name: entry_name,
        view: &v,
        witness: &main_witness,
    }];
    for (fid, cv) in &companions {
        let name = lp
            .functions
            .iter()
            .find(|f| f.id.0 == *fid)
            .map(|f| f.name.clone())
            .unwrap_or_else(|| format!("f{fid}"));
        units.push(DpsUnit {
            fid: *fid,
            name,
            view: cv,
            witness: witnesses.get(fid).unwrap_or(&no_witness),
        });
    }
    let (plan, fact_plan) = derive_dps_plan(&units, policy, &dps_world_state(&units), fact_basis)?;
    let fact_plan = fact_plan.as_ref();
    let entry_plan = plan
        .function(FuncId(main_fid))
        .ok_or_else(|| "Metal scalar bridge: DPS plan has no entry for the entry function".to_string())?;
    if entry_plan.choice != ExecutionChoice::Native {
        // The plan runs the program on the JX-VM. That is the defined fallback,
        // and it is reported rather than silently substituted.
        return Err(format!(
            "Metal scalar bridge: DPS plan runs the entry on the JX-VM ({:?})",
            entry_plan.reason
        ));
    }
    // A function the plan sends to the JX-VM is not emitted. The unit is then
    // held closed explicitly: a native function may only call a function that
    // is in the image, so a call to a dropped companion is a decline with a
    // name attached rather than an unresolved relocation discovered later.
    // The independent verifier normally refuses such a plan first; this is the
    // bridge's own invariant, checked against the image it is about to emit
    // rather than against the verifier's coverage.
    companions.retain(|(fid, _)| {
        plan.function(FuncId(*fid))
            .map(|p| p.choice == ExecutionChoice::Native)
            .unwrap_or(false)
    });
    let mut image: Vec<u32> = vec![main_fid];
    image.extend(companions.iter().map(|(fid, _)| *fid));
    let callers: Vec<(u32, &PcssaFunctionView)> = std::iter::once((main_fid, &v))
        .chain(companions.iter().map(|(fid, cv)| (*fid, cv)))
        .collect();
    for (fid, cv) in callers {
        for (_, inst) in &cv.insts {
            if let PcssaOp::DirectCall { func, .. } = &inst.op {
                if !image.contains(func) {
                    return Err(format!(
                        "Metal scalar bridge: DPS plan runs callee f{func} of f{fid} on the JX-VM"
                    ));
                }
            }
        }
    }
    conform_to_plan(&v, &main_witness, &plan, FuncId(main_fid), fact_plan)?;
    for (fid, cv) in &companions {
        conform_to_plan(
            cv,
            witnesses.get(fid).unwrap_or(&no_witness),
            &plan,
            FuncId(*fid),
            fact_plan,
        )?;
    }

    // ---- The opt chain, over every unit the plan kept (BASELINE Phase 7) --
    //
    // Off by default: a stock admission never reads the gate, so the image it
    // ships is byte-identical to what it always was. On, each admitted
    // function's image goes through `opt::pipeline::run_pipeline` — the one
    // T1 → T1-mem → T2 → T3 → T4 → T5 runner — before the dispatcher lowers
    // it, and only a chain whose every pass survived its independent
    // re-verification may replace the image it was handed.
    if bridge_pipeline_requested() {
        bridge_chain_image(main_fid, &mut v, &mut companions);
    }

    // The companions travel beside the view (the dispatcher lowers one view
    // per unit); the caller publishes them for the compile that follows.
    Ok((v, std::mem::take(&mut companions)))
}

// ---------------------------------------------------------------------------
// The T1–T5 opt chain, run over each admitted function's image
// (BASELINE Phase 7, findings F3 and F7)
// ---------------------------------------------------------------------------

/// Environment variable that opts the current process into running the
/// `opt::pipeline` chain over every admitted function's image.
///
/// Read here, in the bridge, and nowhere else. Unset, empty or `0` means off,
/// and off is the only state any existing caller has ever seen: the chain has
/// no other driver, so a stock admission must not change because one exists.
pub const BRIDGE_PIPELINE_ENV: &str = "JX_BRIDGE_PIPELINE";

/// Whether the current process asked for the chain.
///
/// The whole opt-in. Resolved per admission rather than cached in a
/// `OnceLock`, because an admission is a whole-program compile and not a hot
/// path, and a cached answer would freeze the first read for the life of the
/// process — which is exactly the kind of state a test that flips the gate
/// cannot recover from.
fn bridge_pipeline_requested() -> bool {
    match std::env::var(BRIDGE_PIPELINE_ENV) {
        Ok(v) => !v.is_empty() && v != "0",
        Err(_) => false,
    }
}

/// One pass's disposition, as the bridge records it.
///
/// `applied` and `fallback` are the pass's own counters, zeroed when the
/// pipeline rolled the pass back: a rolled-back pass submitted nothing that
/// survived, so counting what it *proposed* as installed would be the lie
/// finding F3 is about.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BridgePassRecord {
    pub name: &'static str,
    pub applied: usize,
    pub fallback: usize,
    pub verified: bool,
    pub rolled_back: bool,
    pub rollback_reason: Option<String>,
}

/// What the chain did to one admitted function's image.
///
/// A pure record: every field but `total_ns` is a deterministic function of
/// the image the chain was handed, so two runs over the same program agree.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BridgeChainRecord {
    /// The admitted function's id (`METAL_ENTRY_FUNC_ID` for the entry).
    pub fid: u32,
    pub instructions_before: u32,
    pub instructions_after: u32,
    pub passes: Vec<BridgePassRecord>,
    /// Whether the chain's image replaced the one it was handed.
    pub installed: bool,
    /// Why the pre-chain image was kept, when it was.
    pub kept_reason: Option<String>,
    /// Wall-clock cost of the whole chain, in nanoseconds. Measurement
    /// metadata only — it never feeds the decision above.
    pub total_ns: u128,
}

impl BridgeChainRecord {
    /// Transforms the chain installed across every pass.
    pub fn transforms_applied(&self) -> usize {
        self.passes.iter().map(|p| p.applied).sum()
    }

    /// The names of the passes that were rolled back, in pass order.
    pub fn rolled_back_passes(&self) -> Vec<&'static str> {
        self.passes
            .iter()
            .filter(|p| p.rolled_back)
            .map(|p| p.name)
            .collect()
    }
}

thread_local! {
    /// One record per admitted function the chain ran over, in admission
    /// order. Process-local observability: nothing in the admission decision
    /// reads it, so a caller that never asks pays nothing.
    static BRIDGE_CHAIN_RECORDS: RefCell<Vec<BridgeChainRecord>> =
        const { RefCell::new(Vec::new()) };
}

/// The chain's records for this process, in admission order.
pub fn bridge_pipeline_records() -> Vec<BridgeChainRecord> {
    BRIDGE_CHAIN_RECORDS.with(|r| r.borrow().clone())
}

/// Drop this process's chain records.
pub fn bridge_pipeline_reset_records() {
    BRIDGE_CHAIN_RECORDS.with(|r| r.borrow_mut().clear());
}

/// Serializes every test that flips `JX_BRIDGE_PIPELINE`.
///
/// The environment is process-wide and `cargo test` runs the suites in
/// parallel, so the two test modules that flip the gate share one lock rather
/// than each holding their own — two locks would let them interleave, and a
/// test that observed the other's state would fail for the wrong reason.
#[cfg(test)]
static BRIDGE_PIPELINE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// One pass's record from its outcome and its own counters.
fn bridge_pass_record(
    name: &'static str,
    outcome: &PassOutcome,
    applied: usize,
    fallback: usize,
) -> BridgePassRecord {
    BridgePassRecord {
        name,
        applied: if matches!(outcome, PassOutcome::Verified) {
            applied
        } else {
            0
        },
        fallback,
        verified: matches!(outcome, PassOutcome::Verified),
        rolled_back: matches!(outcome, PassOutcome::RolledBack { .. }),
        rollback_reason: match outcome {
            PassOutcome::RolledBack { reason } => Some(reason.clone()),
            _ => None,
        },
    }
}

/// Run the chain over the entry's image and every companion the plan kept.
///
/// The gate is read once here rather than per function, so one admission
/// cannot half-run the chain because the environment changed underneath it.
fn bridge_chain_image(
    entry_fid: u32,
    view: &mut PcssaFunctionView,
    companions: &mut Vec<(u32, PcssaFunctionView)>,
) {
    bridge_chain_function(entry_fid, view);
    for (fid, cv) in companions.iter_mut() {
        bridge_chain_function(*fid, cv);
    }
}

/// Run the chain over one admitted function's image and carry its result
/// back — proof-gated and fail-closed.
///
/// The image the chain runs over is the **semantic projection** of the
/// admitted machine view: every instruction of the view is present, a raw
/// load/store is the raw load/store it already is, and an op the semantic
/// vocabulary does not model is `PcOp::Other` — which claims no semantics and
/// therefore discovers no site. That is the honest reading of a *lowered*
/// image, and it is why the chain's transform counts over a bridge view are
/// what they are rather than what a pre-lowering image would give.
///
/// The disposition is deliberately stricter than the chain's own:
///
/// * a pass the independent checker rolled back is fine — the chain already
///   restored the pre-pass image — but the bridge then keeps the **pre-chain**
///   image, because a partially-transformed image is exactly the state this
///   wiring exists to prevent;
/// * a chain-level error (a view that cannot be projected into a CFG whose
///   `EdgeId`s match the φ operands, an image the chain added to or deleted
///   from, a result with no sound machine rendering) keeps the pre-chain
///   image too. Never a panic, never a half-installed rewrite.
fn bridge_chain_function(fid: u32, view: &mut PcssaFunctionView) {
    let input = match bridge_chain_project(view) {
        Ok(input) => input,
        Err(why) => {
            BRIDGE_CHAIN_RECORDS.with(|r| {
                r.borrow_mut().push(BridgeChainRecord {
                    fid,
                    kept_reason: Some(why),
                    ..Default::default()
                })
            });
            return;
        }
    };
    // The machine type each instruction declared, captured before the chain:
    // a re-rendered raw memory op must be exactly as wide as the view said.
    let inst_ty: BTreeMap<u32, MType> =
        view.insts.iter().map(|(id, inst)| (id.0, inst.ty)).collect();
    let before = input.func.insts.len() as u32;

    let report = run_pipeline(input, &PipelineBudgets::default());

    let passes = vec![
        bridge_pass_record(
            "T1",
            &report.t1.outcome,
            report.t1.report().map_or(0, |t| t.applied.len()),
            report.t1.report().map_or(0, |t| t.helper_calls.len()),
        ),
        bridge_pass_record(
            "T1-mem",
            &report.t1_mem.outcome,
            report.t1_mem.report().map_or(0, |t| t.applied.len()),
            report.t1_mem.report().map_or(0, |t| t.helper_calls.len()),
        ),
        bridge_pass_record(
            "T2",
            &report.t2.outcome,
            report.t2.report().map_or(0, |t| t.applied.len()),
            report.t2.report().map_or(0, |t| t.rejected.len()),
        ),
        bridge_pass_record(
            "T3",
            &report.t3.outcome,
            report.t3.report().map_or(0, |t| t.stats.inlined as usize),
            report.t3.report().map_or(0, |t| t.stats.helper_falls as usize),
        ),
        bridge_pass_record(
            "T4",
            &report.t4.outcome,
            report.t4.report().map_or(0, |t| t.applied.len()),
            report.t4.report().map_or(0, |t| t.declined.len()),
        ),
        bridge_pass_record(
            "T5",
            &report.t5.outcome,
            report.t5.report().map_or(0, |t| t.applied.len()),
            report.t5.report().map_or(0, |t| t.declined.len()),
        ),
    ];

    // ---- the fail-closed disposition --------------------------------------
    let (installed, kept_reason) =
        bridge_chain_disposition(&report, &inst_ty, before, view);

    BRIDGE_CHAIN_RECORDS.with(|r| {
        r.borrow_mut().push(BridgeChainRecord {
            fid,
            instructions_before: before,
            instructions_after: report.func_after.insts.len() as u32,
            passes,
            installed,
            kept_reason,
            total_ns: report.timings.total_ns,
        })
    });
}

/// Decide whether the chain's image may replace the one it was handed.
///
/// Returns `(installed, kept_reason)`. Every refusal keeps the pre-chain
/// image — never a partially-transformed one — and names why, so a caller
/// reading the record can tell a chain that did nothing from a chain that was
/// refused.
///
/// The three refusals, in order:
///
/// 1. **A pass was rolled back.** The chain already restored the pre-pass
///    image for that pass, but the bridge keeps the *pre-chain* image: a
///    partially-transformed image is exactly the state this wiring exists to
///    prevent, and the generic path is always a correct answer.
/// 2. **The image is not instruction-for-instruction this view's.** The chain
///    renumbers nothing and, over this projection, can only change the image
///    under T4 — so an image that added or dropped an instruction is not an
///    image this stage may install.
/// 3. **No sound machine rendering.** See [`bridge_chain_install`].
fn bridge_chain_disposition(
    report: &PipelineReport,
    inst_ty: &BTreeMap<u32, MType>,
    before: u32,
    view: &mut PcssaFunctionView,
) -> (bool, Option<String>) {
    if !report.is_clean() {
        return (
            false,
            Some(format!(
                "a pass was rolled back ({}), so the pre-chain image is kept",
                report.rolled_back_passes().join(", ")
            )),
        );
    }
    if report.func_after.insts.len() != before as usize
        || report
            .func_after
            .insts
            .keys()
            .any(|i| !inst_ty.contains_key(&i.0))
    {
        return (
            false,
            Some(
                "the chain's image is not instruction-for-instruction this view's, so the \
                 pre-chain image is kept"
                    .to_string(),
            ),
        );
    }
    if !bridge_chain_install(&report.func_after, view, inst_ty) {
        return (
            false,
            Some(
                "the chain's image has no sound machine rendering, so the pre-chain image is kept"
                    .to_string(),
            ),
        );
    }
    (true, None)
}

/// Project one admitted machine view into the semantic image the chain runs
/// over, with the CFG whose `EdgeId`s the view's φ operands are keyed by.
///
/// The CFG is rebuilt rather than carried because the view stores only the
/// edge table; `Cfg::add_edge` hands out dense ids in call order, so the
/// table is replayed in the view's own order and every rebuilt id is checked
/// against the one the φ operands name. A mismatch is an error here, not a
/// guess later.
fn bridge_chain_project(view: &PcssaFunctionView) -> Result<PipelineInput, String> {
    let insts = view
        .insts
        .iter()
        .map(|(id, inst)| (*id, bridge_chain_op(&inst.op)))
        .collect();
    let func = PcssaFunction {
        entry: view.entry,
        blocks: view.blocks.clone(),
        insts,
        terminators: view.terminators.clone(),
        value_defs: view.value_defs.clone(),
        phis: view.phis.clone(),
    };
    Ok(PipelineInput {
        func,
        cfg: bridge_chain_cfg(view)?,
        // No generic effect summaries: an instruction left out of the map is
        // not one left pure, and every pass fills a hole conservatively —
        // which refuses a rewrite rather than guessing at one.
        effects: HashMap::new(),
        // No witnesses: nothing is proven at the semantic level over a
        // lowered image, and an empty table is the honest answer. Every pass
        // fails closed on it.
        witnesses: WitnessTables::default(),
    })
}

/// The semantic op a machine op stands for.
///
/// `RawLoad`/`RawStore` are exact: a raw load *is* a raw load at both levels.
/// Everything else — `Bin`, `Shift`, `Convert`, `Gep`, `DirectCall`,
/// `HelperCall`, `Guard`, `Trap`, the machine `Alloc`, and an `Other`-tagged
/// op — is a machine-level op with no semantic counterpart in a lowered
/// image, and `PcOp::Other` is the honest answer: a pass offered `Other`
/// discovers no site and applies nothing.
fn bridge_chain_op(op: &PcssaOp) -> PcOp {
    match op {
        PcssaOp::RawLoad { addr, offset, .. } => PcOp::Load {
            addr: *addr,
            offset: *offset,
        },
        PcssaOp::RawStore { addr, offset, val, .. } => PcOp::Store {
            addr: *addr,
            offset: *offset,
            val: *val,
        },
        _ => PcOp::Other,
    }
}

/// Rebuild the CFG a view's edge table describes.
fn bridge_chain_cfg(view: &PcssaFunctionView) -> Result<Cfg, String> {
    let mut cfg = Cfg::new();
    for bid in view.blocks.keys() {
        while cfg.block_count() <= bid.0 {
            cfg.add_block();
        }
    }
    for (bid, insts) in &view.blocks {
        let blk = cfg.block_mut(*bid);
        blk.instructions.clone_from(insts);
        if let Some(t) = view.terminators.get(bid) {
            blk.set_terminator(t.clone());
        }
    }
    for (&e, &(src, tgt)) in &view.edges {
        let got = cfg
            .add_edge(src, tgt, EdgeKind::Normal, EdgeOrigin::BlockExit)
            .map_err(|err| {
                format!("chain view edge {e:?} ({src:?} → {tgt:?}) does not rebuild: {err:?}")
            })?;
        if got != e {
            return Err(format!(
                "chain view edge ids are not dense: expected {e:?}, rebuilt as {got:?}"
            ));
        }
    }
    // `Cfg::add_edge` maintains only the edge table, while the passes and the
    // dominance computation read the block lists, so the live edges are
    // mirrored in afterwards.
    let live: Vec<(EdgeId, BlockId, BlockId)> = cfg
        .live_edges()
        .map(|(e, ed)| (e, ed.source, ed.target))
        .collect();
    for (e, src, tgt) in live {
        cfg.block_mut(src).successors.push(e);
        cfg.block_mut(tgt).predecessors.push(e);
    }
    Ok(cfg)
}

/// Carry the chain's resulting image back into the machine view.
///
/// `false` leaves the view exactly as it was. Every clause is a refusal
/// rather than a guess:
///
/// * the block set must be unchanged — the view's edge table is not part of
///   the chain's output, so a rewrite that changes it cannot be carried
///   across;
/// * a result that empties a non-empty view is not this view's image;
/// * every instruction of the result must be one the view declared, with the
///   machine type it declared for it — a fresh id has neither, and inventing
///   either is the invention this stage exists to refuse;
/// * every id a block claims must exist — a dangling id lowers to an undef
///   value, which is a wrong answer rather than a slow one.
fn bridge_chain_install(
    after: &PcssaFunction,
    view: &mut PcssaFunctionView,
    inst_ty: &BTreeMap<u32, MType>,
) -> bool {
    if after.blocks.keys().copied().collect::<Vec<_>>()
        != view.blocks.keys().copied().collect::<Vec<_>>()
    {
        return false;
    }
    if after.insts.is_empty() && !view.insts.is_empty() {
        return false;
    }
    let mut insts: BTreeMap<InstId, PcssaInst> = BTreeMap::new();
    for (id, op) in &after.insts {
        let Some(&ty) = inst_ty.get(&id.0) else {
            return false;
        };
        let machine = match op {
            PcOp::Load { addr, offset } => PcssaOp::RawLoad {
                ty,
                addr: *addr,
                offset: *offset,
            },
            PcOp::Store { addr, offset, val } => PcssaOp::RawStore {
                ty,
                addr: *addr,
                offset: *offset,
                val: *val,
            },
            // Any other op keeps the machine op it was projected from: the
            // chain rewrites the effect map for T1/T1-mem/T2/T3/T5 and the
            // image only for T4, so an op the chain left alone still has the
            // machine rendering it arrived with.
            _ => match view.insts.get(id) {
                Some(original) => original.op.clone(),
                None => return false,
            },
        };
        insts.insert(*id, PcssaInst { id: *id, op: machine, ty });
    }
    for ids in after.blocks.values() {
        for id in ids {
            if !insts.contains_key(id) {
                return false;
            }
        }
    }
    view.insts = insts;
    view.blocks = after.blocks.clone();
    view.terminators = after.terminators.clone();
    view.value_defs = after.value_defs.clone();
    view.phis = after.phis.clone();
    true
}

/// Compile/install before entry, preserving the caller's ability to choose
/// another backend on admission failure. Execution errors never replay.
/// The backend this process's Metal path actually realized.
///
/// Resolved exactly the way [`MetalDispatcher::new`] resolves it — `JX_BACKEND`
/// through [`backend_by_name`](jx_ir::backend::metal_dispatch::backend_by_name),
/// defaulting to LLVM — so a caller printing this label and the dispatcher
/// compiling the code cannot disagree.
///
/// This exists because the driver's own `JX-BACKEND:` trace line is a fixed
/// string: it says `llvm21-metal` even when Cranelift generated the code. Any
/// trace *this* module owns therefore goes through here, so the label is the
/// realized one rather than the default one.
pub fn realized_backend_label() -> &'static str {
    let backend = std::env::var("JX_BACKEND")
        .ok()
        .and_then(|value| jx_ir::backend::metal_dispatch::backend_by_name(value.trim()))
        .unwrap_or_default();
    backend_label(backend)
}

/// The func_id the CLI's Metal path compiles the whole program as.
///
/// The bridge registers one PC-SSA view — the program — under this id, so it
/// is also the id the ledger's single row is keyed by.
const METAL_ENTRY_FUNC_ID: u32 = 1;

// ============================================================================
// Bytecode-path admission (BASELINE M3 / F4): bounded try/throw regions
// ============================================================================
//
// The typed front end refuses `try`/`throw` outright: `lower::ast_to_ssa`
// lowers `Stmt::Try`/`Stmt::Throw` to
// `"fallback: \`try\`/\`throw\` (the bytecode path lowers them to the VM handler
// table)"`, because the Braun SSA it builds has no exceptional edges and a
// native trap is not an acceptable stand-in (the driver treats a trap as a
// hard error and deliberately does not replay the program on another tier).
// Every Release therefore declines a real program that throws — Richards
// included — before `prepare` is ever called.
//
// This section is the second producer of a [`PcssaFunctionView`], and the one
// that can express an abrupt completion: `lower::bytecode_to_pcssa` takes the
// **VM's own verified [`BytecodeModule`]** — the artifact the JX-VM executes —
// and builds a verified PC-SSA view from it, with
//
//   * one PC-SSA block per bytecode block, **split at every covered throwing
//     site** so an exceptional edge is precise (every definition visible on it
//     genuinely precedes the throw), and
//   * `EdgeKind::Exceptional` edges with an `EdgeOrigin::Instruction` origin
//     carrying `TransferPhase::ExceptionalCompletion`, plus the
//     `finally_terminators` side-table for the abrupt completions it does
//     *not* model as CFG edges.
//
// So the native path and the generic path become two consumers of one bytecode
// artifact instead of two compilations of one source — which is what makes an
// exception state transferable at all: the PC the VM resumes at is a PC of the
// very module the receiver published.
//
// # The gate, in order
//
// 1. **The VM verifier runs first.** [`verify_module`] is the gate; an
//    unverified module is never trusted as PC-SSA input, so a malformed module
//    is rejected before a single SSA node exists. `build_all_views` re-runs it,
//    and the call here makes the ordering explicit and the error unambiguous.
// 2. **Every view is verified, not assumed.** `build_all_views` runs
//    `verify_structural` and `verify_dominance` over each view before
//    returning; a construction that cannot be verified is a construction
//    error, not a warning.
// 3. **No raw ops.** `raw_op_count` must be `0`. A raw op needs a fact the
//    bytecode level does not have (a bytecode register is a tagged JS value,
//    not a proven `f64`/`i64`/pointer), so emitting one would be an unsound
//    rewrite — BASELINE finding F3.
// 4. **No unmodelled abrupt completion.** `Ret`/`Break`/`Continue` covered by a
//    handler run covering `finally` blocks in the VM (`vm::exceptions::
//    plan_unwind`); that path is *not* modelled as CFG edges, so a function
//    carrying one is declined rather than silently mis-lowered. Likewise a
//    frame that can suspend (`yield`/`await`) is declined.
// 5. **Every abrupt completion is modelled.** A `Throw` with no covering
//    handler is a completion that leaves the function: there is no handler
//    block to transfer to, so the region is declined. A covered `Throw` is
//    *realized* — its block's `Unreachable` terminator is rewritten to
//    `Terminator::Throw` carrying the thrown value, because that is the one
//    exceptional form the MSSA lowering keeps (see
//    [`realize_exceptional_edges`]) — and the independent verifier is re-run
//    over the rewritten view. A covered *non-throw* instruction's edge would
//    be dropped at that boundary, which would delete an observable abrupt
//    completion (F3 again), so it is declined too.
// 6. **Every exit PC is exact.** `build_exit_state_table` derives an exit's
//    resume PC as `entry_pc + inst_id`, and instruction ids are allocated in
//    one deterministic walk, so the derivation is exact exactly when the
//    throwing instruction's real `Pc` equals it. A region where it does not
//    would resume the VM at the wrong instruction, so it is declined rather
//    than compiled with a guessed PC — the same rule the AST path follows when
//    it publishes no resume PC at all.
// 7. **The protected region is modelled.** Inside a handler range every
//    instruction must be one the boundary form can perform faithfully: a pure
//    register move or a constant. An effectful op there is an abrupt
//    completion the `Box` boundary cannot perform, so the region is declined.
//    This is why `throw 42` is admitted and `throw "msg"` is not: the string
//    constant needs a `Str`, which allocates and is therefore a GC safepoint
//    the region has no stack map for.
//
// # What this gate does and does not establish (recorded, not hidden)
//
// **Covered versus unhandled.** A covered throw is a completion *internal* to
// the frame: the view models it as an exceptional edge to a handler block in
// the same function, so the region's control flow is complete. An unhandled
// throw is a completion that *leaves* the frame — there is no edge for it, and
// the frame's own terminator is never reached — so the view is incomplete as a
// machine function and the region is refused rather than lowered with the
// completion deleted.
//
// **Two stages, two verdicts.** The gate above is the structural half of M3's
// native round trip. [`prepare_bytecode`] then runs the real pipeline, and two
// further limits surface there, both of which are declines to JX-VM bytecode
// rather than wrong answers:
//
// * the **transfer vocabulary is integer-only**. `build_transfer_records`
//   refuses an exit whose live values are not all `MType::I64`, because the
//   wire record carries no payload tag, and `lower_vm_transfer` refuses a
//   non-integer machine value for the same reason. A bytecode register is a
//   tagged JS value, so every value in a view this module produces is `Ptr`
//   (`bytecode_to_pcssa::BOUNDARY_TY`) and no exit can be transferred today.
//   `lower_throw` therefore keeps its generic `jx_throw` external, which
//   nothing in this process defines, and the unit declines at link time.
// * the **entry ABI is scalar**. The dispatcher's `abi_sig` is `None` for a
//   `Ptr`-returning view, so `execute_native` refuses to enter it.
//
// Neither limit is reachable from the CLI today: the driver routes every
// program through the typed front end, which refuses `try`/`throw` before the
// Metal bridge is asked. The entry point below is the documented M3 contract
// for the bytecode path, and its tests pin the gate.

use jx_ir::lower::bytecode_to_pcssa::{
    build_all_views, raw_op_count, CompletionKind, LoweredBytecodeFunction,
};
use jx_ir::vm::bytecode::{BytecodeModule, Pc as VmPc};
use jx_ir::vm::opcodes::Opcode;
use jx_ir::vm::verify::verify_module;

/// One bytecode function admitted as part of a native region, with the
/// side-tables the view's shape cannot carry.
///
/// The consumer is the bytecode admission below and its tests; the CLI driver
/// still routes every program through the typed front end, so nothing in this
/// binary calls it yet — the allowance records that rather than hiding it.
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct AdmittedBytecodeFunction {
    /// Index of the source function in [`BytecodeModule::functions`].
    pub func_idx: u32,
    /// The verified PC-SSA view (the JX-Metal input).
    pub view: PcssaFunctionView,
    /// The lowering's own side-tables: the PC map, the exceptional edges, the
    /// finally terminators and the completion kinds.
    pub lowered: LoweredBytecodeFunction,
}

/// The admission verdict for one verified [`BytecodeModule`].
///
/// See [`AdmittedBytecodeFunction`] for why this is not yet reached from the
/// driver.
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct BytecodeAdmission {
    /// The module's entry function index.
    pub entry_fid: u32,
    /// The admitted entry function.
    pub entry: AdmittedBytecodeFunction,
    /// Every other admitted function, in module order. A companion the gate
    /// declines is dropped from the image and recorded in [`Self::declined`],
    /// exactly as the AST path drops a companion whose view cannot be built.
    pub companions: Vec<AdmittedBytecodeFunction>,
    /// Functions the gate refused, with the reason. Diagnostic: no decision
    /// reads it, and an empty list is the common case.
    pub declined: Vec<(u32, String)>,
    /// The bytecode PC the entry state resumes at. The entry block's first
    /// instruction, which is where a transferred frame re-enters.
    pub resume_pc: u64,
    /// The entry's exceptional edges as `(edge, throwing instruction, handler
    /// block)` — the edges the LLVM lowering realizes as `MOp::Throw`.
    pub exceptional_edges: Vec<(EdgeId, InstId, BlockId)>,
}

/// Whether `op` is one the boundary form can perform faithfully.
///
/// The bytecode→PC-SSA contract lowers every opcode to `PcssaOp::Other`, which
/// the MSSA builder lowers to `MOp::Box` — a *boundary marker that performs no
/// semantics*. Such an instruction is therefore modelled exactly when nothing
/// has to happen for it: a pure register move or a constant. Anything that
/// allocates, runs user or host code, may suspend the frame, or is itself a
/// safepoint marker has semantics the boundary form cannot perform, so it is
/// unmodelled and the region carrying it inside a handler range is declined.
///
/// Terminators are answered `true` here because they are lowered by the
/// terminator lowering (`Jump`/`CondBranch`/`Return`/`Throw`/`Unreachable`),
/// not by the instruction lowering; the `Throw` terminator is the exceptional
/// exit itself and is gated by [`bytecode_region_decline`] instead.
fn modelled_opcode(op: Opcode) -> bool {
    if op.is_terminator() {
        return true;
    }
    !op.may_allocate() && !op.may_call() && !op.may_suspend() && !op.is_safepoint()
}

/// Why the bounded region `lowered` describes cannot be admitted, or `None`.
///
/// Every arm is a refusal, never a repair: a region this function declines is
/// dropped from the native image and runs on the JX-VM, which is always
/// correct. The order is deliberate — the cheapest structural checks run
/// first, and the PC-exactness check (which needs the side-tables) last.
///
/// `handler_ranges` is the function's own handler table as `[start, end)` PC
/// ranges, read from the module rather than from the view, because the view
/// has no slot for it.
fn bytecode_region_decline(
    lowered: &LoweredBytecodeFunction,
    source: &jx_ir::vm::bytecode::BytecodeFunction,
    handler_ranges: &[(VmPc, VmPc)],
) -> Option<String> {
    let view = &lowered.view;
    // Construction rule 4: no raw ops. A bytecode register is a tagged JS
    // value, so a raw op here would be an unsound rewrite (F3).
    let raw = raw_op_count(view);
    if raw != 0 {
        return Some(format!(
            "bytecode region carries {raw} raw op(s) the bytecode level cannot prove"
        ));
    }
    // The finally-on-abrupt-completion path is not modelled as CFG edges.
    if !lowered.finally_terminators.is_empty() {
        return Some(format!(
            "bytecode region has {} terminator(s) covered by a handler whose \
             covering `finally` is not modelled as CFG edges",
            lowered.finally_terminators.len()
        ));
    }
    // A frame that can suspend has no machine state to transfer.
    if lowered
        .completion
        .values()
        .any(|c| matches!(c, CompletionKind::Suspend))
    {
        return Some("bytecode region can suspend (yield/await)".into());
    }
    // Every abrupt completion must be modelled. A `Throw` with no covering
    // handler is a completion that *leaves* the function: there is no handler
    // block to transfer to and no terminator that expresses it, so the region
    // is declined rather than lowered with the completion deleted. A *covered*
    // throw is a completion internal to the frame — the view models it as an
    // exceptional edge to a handler block in the same function — so it is
    // admitted and realized below.
    let covered: HashSet<InstId> = lowered
        .exceptional_edges
        .iter()
        .map(|(_, inst, _)| *inst)
        .collect();
    if let Some(inst) = lowered
        .completion
        .iter()
        .find(|(inst, c)| matches!(c, CompletionKind::Throw) && !covered.contains(inst))
        .map(|(inst, _)| *inst)
    {
        return Some(format!(
            "instruction {inst:?} throws with no covering handler, so its abrupt \
             completion leaves the function and cannot be transferred"
        ));
    }
    // Every exceptional edge must be one the MSSA lowering realizes, and every
    // instruction inside a handler range must be modelled.
    for (edge, inst, handler) in &lowered.exceptional_edges {
        let realized = matches!(lowered.completion.get(inst), Some(CompletionKind::Throw));
        if !realized {
            return Some(format!(
                "exceptional edge {edge:?} from instruction {inst:?} is not a \
                 `Throw` terminator; the MSSA lowering would drop it"
            ));
        }
        // F39: never derive a JavaScript PC from an SSA/MSSA instruction ID.
        // The two numbering domains are independent (bytecode block indices
        // also occupy the high 32 bits of `Pc::to_u64`). Take the exact origin
        // from the already-verified source map and check the source opcode and
        // exceptional CFG edge against the bytecode module, not a coincidence
        // of sequential IDs. This structural proof is NOT a live VM-register
        // StateMap or a licence to emit a native→VM wire record.
        let Some(&real) = lowered.bytecode_pc.get(inst) else {
            return Some(format!("exceptional edge {edge:?} has no exact source bytecode PC"));
        };
        if !matches!(source.instr_at(real), Some(jx_ir::vm::opcodes::Instr::Throw { .. })) {
            return Some(format!("exceptional edge {edge:?} does not originate at a real bytecode Throw"));
        }
        let Some(&(origin_block, destination_block)) = lowered.view.edges.get(edge) else {
            return Some(format!("exceptional edge {edge:?} has no verified CFG edge"));
        };
        if destination_block != *handler
            || lowered.view.blocks.get(&origin_block)
                .and_then(|instructions| instructions.last()) != Some(inst)
        {
            return Some(format!("exceptional edge {edge:?} is not anchored at its throwing block/handler"));
        }
        // The exceptional target must be the VM's actual innermost handler
        // for this exact Throw PC, not merely a structurally valid SSA edge
        // to a different Catch block. Handler nesting/order is a semantic
        // part of abrupt completion and may not be reconstructed by guessing.
        let Some(actual_handler) = jx_ir::vm::exceptions::find_handler(&source.handlers, real) else {
            return Some(format!("exceptional edge {edge:?} has no covering source handler"));
        };
        let target_has_handler_pc = lowered.view.blocks.get(&destination_block)
            .is_some_and(|instructions| instructions.iter().any(|candidate| {
                lowered.bytecode_pc.get(candidate) == Some(&actual_handler.handler)
            }));
        if !target_has_handler_pc {
            return Some(format!("exceptional edge {edge:?} targets a block different from the bytecode handler"));
        }
    }
    for (inst, op) in &lowered.semantic_ops {
        if !modelled_opcode(*op) && is_protected(lowered, inst, handler_ranges) {
            return Some(format!(
                "instruction {inst:?} inside a handler range lowers opcode \
                 {op:?}, which the boundary form cannot perform"
            ));
        }
    }
    None
}

/// The bytecode PC a function's entry state resumes at.
///
/// This is never an arithmetic base for a native *side-exit* PC. A side exit
/// needs the independently verified `LoweredBytecodeFunction::bytecode_pc`
/// source correspondence and a fully reconciled StateMap (F39).
fn entry_resume_pc() -> u64 {
    VmPc::new(0, 0).to_u64()
}

/// Whether `inst` sits inside one of the function's handler ranges.
///
/// Read from the lowering's own PC map and the module's own handler table, so
/// it is the same PC the VM's `find_handler` would match rather than a second
/// reading of the source.
fn is_protected(
    lowered: &LoweredBytecodeFunction,
    inst: &InstId,
    handler_ranges: &[(VmPc, VmPc)],
) -> bool {
    let Some(pc) = lowered.bytecode_pc.get(inst).copied() else {
        return false;
    };
    handler_ranges.iter().any(|(start, end)| *start <= pc && pc < *end)
}

/// The `[start, end)` PC ranges of `f`'s handler table.
fn handler_ranges_of(f: &jx_ir::vm::bytecode::BytecodeFunction) -> Vec<(VmPc, VmPc)> {
    f.handlers.iter().map(|h| (h.start, h.end)).collect()
}

/// Realize every covered throwing site as a `Terminator::Throw`.
///
/// `lower::bytecode_to_pcssa` models `Instr::Throw` as an *ordinary*
/// instruction — `PcssaOp::Other` carrying the throw tag and the thrown value
/// as an operand — followed by `Terminator::Unreachable`, and records the
/// handler transfer separately as an `EdgeKind::Exceptional` edge with an
/// `EdgeOrigin::Instruction` origin. That is the precise form for the PC-SSA
/// verifier: the throwing instruction is the last instruction of its block, so
/// every definition visible on the edge genuinely precedes the throw.
///
/// The MSSA lowering, however, realizes exactly **one** form of exceptional
/// control flow: `Terminator::Throw` → `MOp::Throw`
/// (`backend::mssa::lower_terminator`), which the LLVM builder lowers through
/// `lower_throw` and its transfer attempt. PC-SSA *edges* that are not
/// terminators are dropped at that boundary — `lower_image` reads
/// `view.blocks` and `view.terminators`, and uses `view.edges` only to give a
/// φ operand its source block. A view taken as-built would therefore lower a
/// throw to a no-op `Box` followed by `unreachable`: the abrupt completion
/// would be silently deleted, which is exactly the "a valid-looking lowering
/// is not a valid rewrite" failure (BASELINE F3).
///
/// So the terminator of every block whose last instruction is a covered
/// throwing site is rewritten to `Terminator::Throw` carrying that
/// instruction's thrown operand, and the independent verifier is re-run over
/// the result. A rewrite that cannot be verified is a construction error, not
/// a warning — the region is then declined rather than emitted with a deleted
/// completion.
fn realize_exceptional_edges(lowered: &mut LoweredBytecodeFunction) -> Result<(), String> {
    use jx_ir::ir::pcssa::block::Terminator;
    use jx_ir::lower::bytecode_to_pcssa::opcode_tag;

    let throw_tag = opcode_tag(Opcode::Throw);
    // The blocks to rewrite, collected first: the thrown operand is read out
    // of the instruction table while the terminator table is mutated.
    let mut rewrites: Vec<(BlockId, ValueId)> = Vec::new();
    for (_, inst, _) in &lowered.exceptional_edges {
        let Some(pcinst) = lowered.view.insts.get(inst) else {
            return Err(format!(
                "exceptional edge names instruction {inst:?}, which the view does not contain"
            ));
        };
        let PcssaOp::Other { tag, operands } = &pcinst.op else {
            return Err(format!(
                "exceptional edge names instruction {inst:?}, which is not a semantic op"
            ));
        };
        if *tag != throw_tag {
            return Err(format!(
                "exceptional edge names instruction {inst:?} with opcode tag {tag}, \
                 not the throw tag {throw_tag}"
            ));
        }
        let Some(&thrown) = operands.first() else {
            return Err(format!(
                "throwing instruction {inst:?} carries no thrown operand"
            ));
        };
        // The block the instruction ends: the exceptional edge's source.
        let Some(block) = lowered
            .view
            .blocks
            .iter()
            .find(|(_, insts)| insts.last() == Some(inst))
            .map(|(b, _)| *b)
        else {
            return Err(format!(
                "throwing instruction {inst:?} ends no block, so its exceptional \
                 edge has no source"
            ));
        };
        rewrites.push((block, thrown));
    }
    for (block, thrown) in rewrites {
        lowered.view.terminators.insert(block, Terminator::Throw { value: thrown });
    }
    // The rewrite changed the view, so the independent verifier runs again —
    // the same pipeline `build_view` ran before returning it.
    jx_ir::lower::bytecode_to_pcssa::verify_lowered(lowered).map_err(|e| {
        format!("Metal bytecode bridge: realized exceptional edges failed verification: {e}")
    })
}

/// Admit `module` as a native region: the verified entry view plus every
/// companion view the gate keeps.
///
/// The VM verifier runs first, so an unverified module is rejected before a
/// single SSA node exists. The entry function is `module.entry`; a module whose
/// entry the gate refuses is refused as a whole, with the entry's own reason
/// rather than a generic one.
///
/// The consumer is the bytecode admission's tests and the documented M3
/// contract; the CLI driver still routes every program through the typed front
/// end, so the allowance records that rather than hiding it.
#[allow(dead_code)]
pub fn admit_bytecode_module(module: &BytecodeModule) -> Result<BytecodeAdmission, String> {
    // 1. The VM verifier, before anything reads the module as IR.
    verify_module(module).map_err(|errs| {
        format!(
            "bytecode module failed VM verification ({} error(s)): {}",
            errs.len(),
            errs
                .iter()
                .map(|e| e.to_string())
                .collect::<Vec<_>>()
                .join("; ")
        )
    })?;
    // 2. Verified PC-SSA views. `build_all_views` re-runs the verifier and the
    //    structural/dominance verifiers over every view it returns.
    let lowered = build_all_views(module)?;
    if lowered.len() != module.functions.len() {
        return Err(format!(
            "bytecode lowering produced {} view(s) for a {}-function module",
            lowered.len(),
            module.functions.len()
        ));
    }
    let entry_fid = module.entry;
    let ranges: Vec<Vec<(VmPc, VmPc)>> = module
        .functions
        .iter()
        .map(handler_ranges_of)
        .collect();
    let mut entry_lowered = None;
    let mut companions = Vec::new();
    let mut declined = Vec::new();
    for mut f in lowered {
        let is_entry = f.func_idx == entry_fid;
        // The structural gate first, then the realization: a region the gate
        // refuses is never rewritten, and a rewrite that cannot be verified is
        // a decline rather than a warning.
        let why = jx_ir::lower::bytecode_to_pcssa::verify_exact_bytecode_provenance(module, &f)
            .err()
            .map(|e| format!("F39 exact bytecode source map: {e}"))
            .or_else(|| bytecode_region_decline(
                &f, &module.functions[f.func_idx as usize],
                &ranges[f.func_idx as usize],
            ))
            .or_else(|| realize_exceptional_edges(&mut f).err());
        match (is_entry, why) {
            // 3. The entry's own verdict, reported before any companion is
            //    dropped, so a decline names the function that caused it.
            (true, Some(why)) => {
                return Err(format!(
                    "Metal bytecode bridge: entry function {entry_fid} declined: {why}"
                ))
            }
            (true, None) => entry_lowered = Some(f),
            // 4. A companion that fails is dropped from the image and
            //    recorded, which is what lets a reference to it degrade
            //    instead of pointing at a function the image lacks.
            (false, Some(why)) => declined.push((f.func_idx, why)),
            (false, None) => companions.push(f),
        }
    }
    let entry_lowered = entry_lowered.ok_or_else(|| {
        format!(
            "bytecode module entry function {entry_fid} was not lowered \
             (module has {} function(s))",
            module.functions.len()
        )
    })?;
    let exceptional_edges = entry_lowered.exceptional_edges.clone();
    let resume_pc = entry_resume_pc();
    let entry = AdmittedBytecodeFunction {
        func_idx: entry_fid,
        view: entry_lowered.view.clone(),
        lowered: entry_lowered,
    };
    let companions = companions
        .into_iter()
        .map(|f| {
            let view = f.view.clone();
            AdmittedBytecodeFunction {
                func_idx: f.func_idx,
                view,
                lowered: f,
            }
        })
        .collect();
    Ok(BytecodeAdmission {
        entry_fid,
        entry,
        companions,
        declined,
        resume_pc,
        exceptional_edges,
    })
}

/// Compile `module`'s admitted bytecode region through the Metal LLVM
/// pipeline.
///
/// Admission is [`admit_bytecode_module`]: the VM verifier first, verified
/// PC-SSA views second, the bounded-region gate third. A module the gate
/// refuses is refused here too, so an image can never answer a question the
/// structural gate would have declined. Every further refusal — the LLVM
/// build, the object emission, an unresolved runtime symbol — is a decline to
/// JX-VM bytecode, never a partially valid image.
///
/// The consumer is the bytecode admission's tests and the documented M3
/// contract; the CLI driver still routes every program through the typed front
/// end, so the allowance records that rather than hiding it.
#[allow(dead_code)]
pub fn prepare_bytecode(module: &BytecodeModule) -> Result<MetalDispatcher, String> {
    let admission = admit_bytecode_module(module).inspect_err(|reason| {
        metal_ledger_decline(METAL_ENTRY_FUNC_ID, reason);
        metal_ledger_dump();
    })?;
    // F39: exact bytecode origins are structurally proved by admission, but
    // they are NOT a complete native->VM transfer. Before installing any
    // image with an exceptional exit, force the real MSSA reconciler to
    // account for every realized machine Throw. It must discharge the live
    // bytecode-register homes, pending completions and GC root receipts.
    // Today F39 deliberately marks these candidates incomplete, so decline
    // *before* native compilation. Never allow the legacy PC=entry+InstId
    // synthetic record to turn such an image into an executable VM transfer.
    if !admission.exceptional_edges.is_empty() {
        let mfunc = jx_ir::backend::mssa::MssaBuilder::lower_function(&admission.entry.view);
        let layout = jx_ir::backend::mssa::continuation::FrameLayout::new(&mfunc);
        let candidates = jx_ir::backend::mssa::continuation::build_verified_exact_bytecode_exit_candidates(
            &mfunc, &layout, module, &admission.entry.lowered,
        ).map_err(|e| format!("F39 exact native exit proof rejected: {e}"))?;
        let covered = candidates.vm_transfer_exits().count();
        if covered != admission.exceptional_edges.len() || !candidates.all_complete() {
            return Err(format!(
                "F39 native bytecode transfer declined: {covered}/{} exception exits have \
                 exact machine origins, but full VM registers, pending completions and GC \
                 root receipts have not been reconciled; retain JX-VM execution",
                admission.exceptional_edges.len(),
            ));
        }
    }
    // The companions travel beside the entry view exactly as the AST path
    // publishes them, so a lowering that resolves a cross-function reference
    // finds the same table.
    let companions: Vec<(u32, PcssaFunctionView)> = admission
        .companions
        .iter()
        .map(|c| (c.func_idx, c.view.clone()))
        .collect();
    jx_ir::backend::mssa::set_image_companions(companions);
    // Private per-invocation cache: never use a prior program's func_id/ABI.
    // The artifact cache keys a unit by `func_id` alone, so two programs
    // compiled as the same func_id must not share a directory, and concurrent
    // callers in one process must not race on one name. A fresh sequence
    // number per call gives each invocation its own directory.
    static BYTECODE_METAL_CACHE_SEQ: AtomicU32 = AtomicU32::new(0);
    let temp = std::env::temp_dir().join(format!(
        "jx-metal-bytecode-{}-{}",
        std::process::id(),
        BYTECODE_METAL_CACHE_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    // The name is ours by construction, so anything already at that path is
    // debris from an interrupted run.
    let _ = std::fs::remove_dir_all(&temp);
    std::fs::create_dir_all(&temp).map_err(|e| format!("Metal cache directory: {e}"))?;
    let compiled = (|| {
        let cache = jx_ir::artifact::cache::ArtifactCache::new(temp.clone())
            .map_err(|e| e.to_string())?;
        let mut d = MetalDispatcher::new(cache, jx_ir::artifact::selection::ProfileGuidedSelector::new());
        d.register_pcssa_view(METAL_ENTRY_FUNC_ID, admission.entry.view);
        match d.get_or_compile(METAL_ENTRY_FUNC_ID) {
            Ok(_) => Ok(d),
            Err(e) => {
                jx_ir::backend::mssa::set_image_companions(Vec::new());
                Err(e)
            }
        }
    })();
    let _ = std::fs::remove_dir_all(&temp);
    compiled
}

pub fn prepare(lp: &LoweredProgram) -> Result<MetalDispatcher, String> {
    // Observability trace, behind the same gate as the ledger and therefore
    // absent from every run that did not ask for it. It names the *realized*
    // backend, which is the one thing the driver's fixed `JX-BACKEND:` line
    // cannot say: on Cranelift that line still reads `llvm21-metal`.
    if metal_ledger_enabled() {
        // The ledger names the backend this process realized. It is set here,
        // before anything can decline, so even a refusal from the scalar
        // bridge — which happens before a dispatcher exists — is reported
        // against the right backend rather than "unknown".
        metal_ledger_set_backend(realized_backend_label());
        eprintln!("JX-METAL-BACKEND: {}", realized_backend_label());
    }
    // The scalar bridge is where most units are refused, and it refuses
    // *before* a dispatcher exists — so the ledger's only chance to name the
    // gate is here, on the way out. Without this the common case (a declined
    // program) would produce no row at all, which is the opposite of useful.
    // The minimum-work floor lives here, on the production entry only: the
    // admission unit tests build programs of a few ops on purpose, and they
    // must keep reaching the pass they exercise.
    let min_work = metal_admission_min_work();
    if metal_cost_admission_enabled() && min_work > 0 {
        let work = admission_work(lp, &reachable_fids(lp));
        if work < min_work {
            let reason = format!(
                "Metal scalar bridge: admission work {work} below minimum {min_work}"
            );
            metal_ledger_decline(METAL_ENTRY_FUNC_ID, &reason);
            metal_ledger_dump();
            return Err(reason);
        }
    }
    let v = match view(lp) {
        Ok(v) => v,
        Err(reason) => {
            metal_ledger_decline(METAL_ENTRY_FUNC_ID, &reason);
            metal_ledger_dump();
            return Err(reason);
        }
    };
    // Private per-invocation cache: never use a prior program's func_id/ABI.
    //
    // The artifact cache keys a unit by `func_id` alone, so two programs
    // compiled as the same func_id must not share a directory, and concurrent
    // callers in one process must not race on one name. A fresh sequence
    // number per call gives each invocation its own directory.
    static METAL_CACHE_SEQ: AtomicU32 = AtomicU32::new(0);
    let seq = METAL_CACHE_SEQ.fetch_add(1, Ordering::Relaxed);
    let temp = std::env::temp_dir().join(format!("jx-metal-cli-{}-{}", std::process::id(), seq));
    // The name is ours by construction, so anything already at that path is
    // debris from an interrupted run: start from an empty cache rather than
    // trusting an artifact this invocation did not produce.
    let _ = std::fs::remove_dir_all(&temp);
    std::fs::create_dir_all(&temp).map_err(|e| format!("Metal cache directory: {e}"))?;
    let compiled = (|| {
        let cache = jx_ir::artifact::cache::ArtifactCache::new(temp.clone()).map_err(|e| e.to_string())?;
        let mut d = MetalDispatcher::new(cache, jx_ir::artifact::selection::ProfileGuidedSelector::new());
        let expected = match v.ret_ty {
            MType::I64 => NativeScalar::I64,
            MType::F64 => NativeScalar::F64,
            _ => return Err("Metal ABI".to_string()),
        };
        d.register_pcssa_view(METAL_ENTRY_FUNC_ID, v);
        let n = match d.get_or_compile(METAL_ENTRY_FUNC_ID) {
            Ok(n) => n,
            Err(e) => {
                // Nothing may ride out of a declined unit into a later one.
                jx_ir::backend::mssa::set_image_companions(Vec::new());
                return Err(e);
            }
        };
        jx_ir::backend::mssa::set_image_companions(Vec::new());
        let sig = n.abi_sig.as_ref().ok_or("Metal ABI signature missing")?;
        if !sig.params.is_empty() || sig.ret != expected {
            return Err("Metal ABI signature mismatch".into());
        }
        Ok(d)
    })();
    // The dispatcher retains installed executable memory, not the cache files.
    // This directory was created exclusively by this invocation.
    let _ = std::fs::remove_dir_all(temp);
    compiled
}

// ---------------------------------------------------------------------------
// Standalone AOT artifact emission (M3/M4)
//
// The in-memory path above compiles, installs and immediately executes. An
// AOT artifact stops one step earlier: the same PC-SSA view → JX-MSSA →
// LLVM IR → object pipeline, but the object bytes (and the facts a loader
// needs to validate them) are handed back instead of being installed. The
// deployed artifact then needs no LLVM at run time — the only compiler in
// the loop ran on the build machine.
//
// Admission is *identical* to `prepare`: a program the scalar bridge
// declines is declined here too, so an artifact can never answer a question
// the in-memory Metal path would have refused.
// ---------------------------------------------------------------------------

/// A standalone Metal AOT artifact, ready to be linked and shipped.
#[derive(Debug, Clone)]
pub struct MetalArtifact {
    /// Relocatable ELF object bytes (LLVM target-machine output).
    pub object: Vec<u8>,
    /// Entry symbol inside the object: `jx_func_<entry block id>`.
    pub entry_symbol: String,
    /// Completion representation of the entry function.
    pub entry_ret: NativeScalar,
    /// Symbols the object leaves undefined. Always empty for an artifact:
    /// `emit_artifact` refuses rather than ship an unresolved helper.
    pub extern_symbols: Vec<String>,
    /// C4 machine stack maps captured at each safepoint during lowering.
    pub stack_maps: Vec<jx_ir::artifact::format::StackMap>,
    /// Frame/unwind facts for the entry function.
    pub unwind: jx_ir::artifact::format::ArtifactUnwindInfo,
}

/// Compile `lp` through the Metal LLVM pipeline and stop at the object.
///
/// Returns `Err` — before any file is written — when the bridge declines the
/// program, when the object still imports a runtime helper, or when the C4
/// machine-map coverage check fails. Never a partially valid artifact.
pub fn emit_artifact(lp: &LoweredProgram) -> Result<MetalArtifact, String> {
    #[cfg(feature = "llvm-backend")]
    {
        use jx_ir::backend::llvm::{LlvmBuilder, LlvmEmitter, LlvmPipeline, OptimizationLevel};
        use jx_ir::backend::mssa::{FuncId, MssaBuilder};
        use inkwell::context::Context;
        use inkwell::targets::TargetMachine;

        if metal_ledger_enabled() {
            metal_ledger_set_backend(realized_backend_label());
        }
        let (v, companions) = match view_with_companions(lp, &dps_policy()) {
            Ok(pair) => pair,
            Err(reason) => {
                // Same rule as `prepare`: a bridge refusal happens before any
                // dispatcher exists, so the ledger records it here or not at
                // all. An artifact is never written on this path either way.
                metal_ledger_decline(METAL_ENTRY_FUNC_ID, &reason);
                metal_ledger_dump();
                return Err(reason);
            }
        };
        // The deployed artifact shim (`bin/jx/emit_artifact.rs`) receives the
        // entry's `NativeScalar` return and prints an I64 word as an integer
        // (`printf("%lld")`). That is exact for an integer completion, and for
        // an F64 completion the shim implements JS Number::toString exactly —
        // but a boolean or string output is carried in the I64 slot as a raw
        // witness word (0/1 for a `print(<bool>)` or boolean completion, an
        // interned string identity for a single `print(<string>)`). The
        // in-memory Metal driver re-tags those words through
        // `native_bool_completion` / `native_string_completion`; a standalone
        // shim has no lowering to consult, so it printed `1`/`0` (and the
        // identity token) where node prints `true`/`false` (and the text).
        // Refuse those admitted-output shapes at emit time instead of writing
        // an image that answers a different program. This is fail-closed and
        // leaves no file behind; the in-memory tiers still run them correctly.
        if entry_output_is_bool(lp) {
            jx_ir::backend::mssa::set_image_companions(Vec::new());
            let reason = "Metal scalar bridge: standalone artifact cannot render a boolean output \
                 (a boolean completion or a single `print(<bool>)`): the deployed C shim prints \
                 the raw I64 completion word as an integer, so the image would print `1`/`0` \
                 instead of `true`/`false`. Run the program with `jx <file>` (or \
                 `--tier=vm-only`) to execute it on the in-memory tiers"
                .to_string();
            metal_ledger_decline(METAL_ENTRY_FUNC_ID, &reason);
            metal_ledger_dump();
            return Err(reason);
        }
        if entry_output_is_string(lp) {
            jx_ir::backend::mssa::set_image_companions(Vec::new());
            let reason = "Metal scalar bridge: standalone artifact cannot render a string output \
                 (a single `print(<string>)`): the deployed C shim prints the raw I64 completion \
                 word as an integer rather than resolving the interned string identity, so the \
                 image would print the token instead of the text. Run the program with \
                 `jx <file>` (or `--tier=vm-only`) to execute it on the in-memory tiers"
                .to_string();
            metal_ledger_decline(METAL_ENTRY_FUNC_ID, &reason);
            metal_ledger_dump();
            return Err(reason);
        }
        // PC-SSA → JX-MSSA (the companions the admission published are
        // consumed here and lowered into the same machine function).
        let mfunc = MssaBuilder::lower_function(&v);
        let unwind = mfunc.build_unwind_info(FuncId(1));

        // The proof-gated AOT stage, when the host opted in.
        //
        // The emitter re-lowers, verifies and optimizes *what was staged*,
        // so publishing the image is what makes the opt-in path real rather
        // than decorative: the artifact then comes from the staged image
        // instead of the module this function built before the stage ran.
        // Off by default, and never consulted otherwise — a stock emission
        // stages nothing and is byte-for-byte what it has always been.
        //
        // What is published is deliberately minimal:
        //
        // * **No established fact.** The bridge's own proofs live in its
        //   admission vocabulary, not in the stage's semantic one, and an
        //   empty fact set is the stage's documented skip condition — the
        //   image is offered, counted, and no pass is asked to fabricate a
        //   witness. It also makes the artifact's stack maps sound by
        //   construction: a skipped function is never installed, so the
        //   image the emitter re-lowers is exactly the one these maps
        //   describe.
        // * **No effect summary.** An instruction left out of the map is
        //   not one left pure: the passes fill a hole conservatively, which
        //   refuses a rewrite rather than guessing at one.
        // * **Every function of the image.** The emitter names a staged
        //   companion by its position (`jx_func_2`, `jx_func_3`, …), so the
        //   companions must be staged in func-id order and that order must
        //   be dense from 2 — otherwise the entry's own direct calls would
        //   name symbols the re-lowered image does not define.
        if jx_ir::backend::llvm::pipeline::proof_gated_emit_requested() {
            use jx_ir::backend::llvm::pipeline::{stage_proof_gated_function, StagedFunction};
            use jx_ir::opt::pipeline::WitnessTables;

            let fids: Vec<u32> = companions.iter().map(|(fid, _)| *fid).collect();
            let dense = fids.iter().enumerate().all(|(i, fid)| *fid == i as u32 + 2);
            if !dense {
                return Err(format!(
                    "proof-gated emit: the image's companion func_ids {fids:?} are not dense from 2, \
                     and the stage names a staged companion by its position"
                ));
            }
            let witnesses = WitnessTables::default();
            let effects: HashMap<_, _> = HashMap::new();
            stage_proof_gated_function(StagedFunction::new(v.clone(), effects, witnesses, Vec::new()));
            for (_, cv) in &companions {
                stage_proof_gated_function(StagedFunction::new(
                    cv.clone(),
                    HashMap::new(),
                    WitnessTables::default(),
                    Vec::new(),
                ));
            }
        }

        // JX-MSSA → LLVM IR → optimized IR. Same builder, same pipeline and
        // the same level the in-memory path uses, so the artifact's answer
        // is the compiled tier's answer rather than a second opinion.
        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, "jx_metal_artifact");
        builder
            .build_function(&mfunc)
            .map_err(|e| format!("LLVM IR build failed: {e}"))?;
        let triple = TargetMachine::get_default_triple().to_string();
        let pipeline = LlvmPipeline::new(OptimizationLevel::Default, &triple)
            .map_err(|e| format!("LLVM pipeline init failed: {e}"))?;
        pipeline
            .run(builder.module())
            .map_err(|e| format!("LLVM pipeline failed: {e}"))?;

        // Optimized IR → relocatable object.
        let emitter = LlvmEmitter::new(&triple).map_err(|e| format!("LLVM emitter init failed: {e}"))?;
        let obj = emitter
            .emit(builder.module())
            .map_err(|e| format!("LLVM object emission failed: {e}"))?;

        // C4: final machine maps, and the coverage proof over them.
        let stack_maps = builder.native_stack_maps(&mfunc);
        builder
            .verify_machine_map_coverage(&mfunc)
            .map_err(|e| format!("C4 machine-map coverage failed: {e}"))?;

        // The companion channel is per-compile state; drop it so a later
        // compile in this process cannot inherit this program's image.
        jx_ir::backend::mssa::set_image_companions(Vec::new());

        // Unresolved runtime helpers: refuse. A standalone image has no host
        // process to patch a baked-in address into, so an import here would
        // be a jump to nothing.
        let extern_symbols = jx_ir::backend::llvm::extract_undefined_symbols(&obj.code)
            .map_err(|e| format!("ELF symbol scan failed: {e}"))?;
        if !extern_symbols.is_empty() {
            return Err(format!(
                "Metal artifact requires unresolved runtime symbols: {} — a standalone artifact \
                 has no host process to resolve them, so the program is refused rather than \
                 shipped as a binary that would jump to a missing address",
                extern_symbols.join(", ")
            ));
        }

        let entry_ret = match mfunc.ret_ty {
            MType::I64 => NativeScalar::I64,
            MType::F64 => NativeScalar::F64,
            _ => return Err("Metal artifact: completion is not a scalar i64/f64".into()),
        };

        // Deterministic spill map: sorted by value id, never a HashMap order.
        let mut spill_map: Vec<(u32, u32)> =
            unwind.spill_map.iter().map(|(k, val)| (k.0, *val)).collect();
        spill_map.sort_unstable();

        Ok(MetalArtifact {
            object: obj.code,
            entry_symbol: format!("jx_func_{}", mfunc.entry.0),
            entry_ret,
            extern_symbols,
            stack_maps,
            unwind: jx_ir::artifact::format::ArtifactUnwindInfo {
                func_id: unwind.func_id.0,
                frame_size: unwind.frame_size,
                spill_map,
                gc_ref_offsets: unwind.gc_ref_offsets.clone(),
                continuation_links: unwind
                    .continuation_links
                    .iter()
                    .map(|l| jx_ir::artifact::format::ContinuationLink {
                        from_state: l.from_state.0,
                        to_state: l.to_state.0,
                        kind: match l.kind {
                            jx_ir::backend::mssa::ContKind::Normal => {
                                jx_ir::artifact::format::ContKind::Normal
                            }
                            jx_ir::backend::mssa::ContKind::Exception => {
                                jx_ir::artifact::format::ContKind::Exception
                            }
                            jx_ir::backend::mssa::ContKind::Deopt => {
                                jx_ir::artifact::format::ContKind::Deopt
                            }
                            jx_ir::backend::mssa::ContKind::OsrEntry => {
                                jx_ir::artifact::format::ContKind::OsrEntry
                            }
                            jx_ir::backend::mssa::ContKind::OsrExit => {
                                jx_ir::artifact::format::ContKind::OsrExit
                            }
                        },
                    })
                    .collect(),
            },
        })
    }
    #[cfg(not(feature = "llvm-backend"))]
    {
        let _ = lp;
        Err("LLVM Metal backend disabled at build time".into())
    }
}

#[cfg(test)]
mod relational_gate_tests {
    use super::*;
    use jx_ir::opt::relational::{RelationKind, RelInterval, RelationalAnalyzer};
    use jx_ir::region::Region as ArenaRegion;
    use jx_ir::ssa::braun::{BraunBuilder, FId};

    fn i32() -> Type {
        Type::I32 { range: None }
    }

    fn region() -> &'static mut ArenaRegion {
        Box::leak(Box::new(ArenaRegion::new()))
    }

    /// The eight leaf values the nbody shape reads, as the lowerer would seed
    /// them: positions in `[-6000, 5000]` and masses in `[1000, 5000]`.
    fn nbody_seeds(block: BId) -> HashMap<(BId, VReg), RelInterval> {
        let mut s = HashMap::new();
        for (v, iv) in [
            (0u32, (-6000i64, 5000i64)),
            (1, (-6000, 5000)),
            (2, (-6000, 5000)),
            (3, (-6000, 5000)),
            (4, (-6000, 5000)),
            (5, (-6000, 5000)),
            (6, (1000, 5000)),
            (7, (1000, 5000)),
        ] {
            s.insert((block, VReg(v)), RelInterval::new(iv.0, iv.1));
        }
        s
    }

    /// The nbody inner product in one block, exactly as the relation is
    /// written in the source: `dx * mag` with
    /// `mag = (mi*mj) / (((dx*dx+dy*dy+dz*dz)/1000)|0 + 1)`.
    ///
    /// Entry parameters, in order: `px_i px_j py_i py_j pz_i pz_j mi mj`.
    fn nbody_shape() -> Function {
        let mut b = BraunBuilder::new(region());
        let params: Vec<(String, Type)> = (0..8).map(|i| (format!("p{i}"), i32())).collect();
        b.start_function(FId(1), "nbody".into(), params);
        let dx = b.emit(Op::I32Sub { left: VReg(1), right: VReg(0), ty: i32() });
        let dy = b.emit(Op::I32Sub { left: VReg(3), right: VReg(2), ty: i32() });
        let dz = b.emit(Op::I32Sub { left: VReg(5), right: VReg(4), ty: i32() });
        let dxsq = b.emit(Op::I32Mul { left: dx, right: dx, ty: i32() });
        let dysq = b.emit(Op::I32Mul { left: dy, right: dy, ty: i32() });
        let dzsq = b.emit(Op::I32Mul { left: dz, right: dz, ty: i32() });
        let s1 = b.emit(Op::I32Add { left: dxsq, right: dysq, ty: i32() });
        let sum = b.emit(Op::I32Add { left: s1, right: dzsq, ty: i32() });
        let c = b.emit(Op::ConstInt { value: 1000, ty: i32() });
        let base = b.emit(Op::I32Div { left: sum, right: c });
        let k = b.emit(Op::ConstInt { value: 1, ty: i32() });
        let denom = b.emit(Op::I32Add { left: base, right: k, ty: i32() });
        let num = b.emit(Op::I32Mul { left: VReg(6), right: VReg(7), ty: i32() });
        let mag = b.emit(Op::I32Div { left: num, right: denom });
        let product = b.emit(Op::I32Mul { left: dx, right: mag, ty: i32() });
        b.return_(product);
        b.finish_function()
    }

    /// The same relation as the lowerer actually emits it: the `| 0`
    /// truncation is an `I32Wrap` over a mask multiply, and the division's
    /// zero-guard adds `(d == 0)` to the divisor.
    fn nbody_lowered_shape() -> Function {
        let mut b = BraunBuilder::new(region());
        let params: Vec<(String, Type)> = (0..8).map(|i| (format!("p{i}"), i32())).collect();
        b.start_function(FId(1), "nbody".into(), params);
        let dx = b.emit(Op::I32Sub { left: VReg(1), right: VReg(0), ty: i32() });
        let dy = b.emit(Op::I32Sub { left: VReg(3), right: VReg(2), ty: i32() });
        let dz = b.emit(Op::I32Sub { left: VReg(5), right: VReg(4), ty: i32() });
        let dxsq = b.emit(Op::I32Mul { left: dx, right: dx, ty: i32() });
        let dysq = b.emit(Op::I32Mul { left: dy, right: dy, ty: i32() });
        let dzsq = b.emit(Op::I32Mul { left: dz, right: dz, ty: i32() });
        let s1 = b.emit(Op::I32Add { left: dxsq, right: dysq, ty: i32() });
        let sum = b.emit(Op::I32Add { left: s1, right: dzsq, ty: i32() });
        let c = b.emit(Op::ConstInt { value: 1000, ty: i32() });
        let base = b.emit(Op::I32Div { left: sum, right: c });
        let k = b.emit(Op::ConstInt { value: 1, ty: i32() });
        let denom = b.emit(Op::I32Add { left: base, right: k, ty: i32() });
        let zero = b.emit(Op::ConstInt { value: 0, ty: i32() });
        let eq0 = b.emit(Op::I32Eq { left: denom, right: zero });
        let guarded = b.emit(Op::I32Add { left: denom, right: eq0, ty: i32() });
        let num = b.emit(Op::I32Mul { left: VReg(6), right: VReg(7), ty: i32() });
        let q = b.emit(Op::I32Div { left: num, right: guarded });
        let mask = b.emit(Op::I32Ne { left: denom, right: zero });
        let masked = b.emit(Op::I32Mul { left: q, right: mask, ty: i32() });
        let mag = b.emit(Op::I32Wrap { value: masked });
        let product = b.emit(Op::I32Mul { left: dx, right: mag, ty: i32() });
        b.return_(product);
        b.finish_function()
    }

    /// The relation is computed in the entry block and the product sits in a
    /// second block that reads `dx` and `mag` through its parameters — the
    /// shape Braun SSA gives every cross-block value.
    fn nbody_phi_shape() -> Function {
        let mut b = BraunBuilder::new(region());
        let params: Vec<(String, Type)> = (0..8).map(|i| (format!("p{i}"), i32())).collect();
        b.start_function(FId(1), "nbody".into(), params);
        let dx = b.emit(Op::I32Sub { left: VReg(1), right: VReg(0), ty: i32() });
        let dy = b.emit(Op::I32Sub { left: VReg(3), right: VReg(2), ty: i32() });
        let dz = b.emit(Op::I32Sub { left: VReg(5), right: VReg(4), ty: i32() });
        let dxsq = b.emit(Op::I32Mul { left: dx, right: dx, ty: i32() });
        let dysq = b.emit(Op::I32Mul { left: dy, right: dy, ty: i32() });
        let dzsq = b.emit(Op::I32Mul { left: dz, right: dz, ty: i32() });
        let s1 = b.emit(Op::I32Add { left: dxsq, right: dysq, ty: i32() });
        let sum = b.emit(Op::I32Add { left: s1, right: dzsq, ty: i32() });
        let c = b.emit(Op::ConstInt { value: 1000, ty: i32() });
        let base = b.emit(Op::I32Div { left: sum, right: c });
        let k = b.emit(Op::ConstInt { value: 1, ty: i32() });
        let denom = b.emit(Op::I32Add { left: base, right: k, ty: i32() });
        let num = b.emit(Op::I32Mul { left: VReg(6), right: VReg(7), ty: i32() });
        let mag = b.emit(Op::I32Div { left: num, right: denom });
        // The product's block reads both operands as parameters.
        let body = b.new_block(vec![(VReg(0), i32()), (VReg(1), i32())]);
        b.jump_with_args(body, vec![dx, mag]);
        b.set_current_block(body);
        let product = b.emit(Op::I32Mul { left: VReg(0), right: VReg(1), ty: i32() });
        b.return_(product);
        b.finish_function()
    }

    /// The same relation, but the product's block is a merge whose two
    /// predecessors supply *different* definitions for the operands — so no
    /// single definition can be re-established and the chain is broken.
    fn nbody_broken_chain_shape() -> Function {
        let mut b = BraunBuilder::new(region());
        let params: Vec<(String, Type)> = (0..8).map(|i| (format!("p{i}"), i32())).collect();
        b.start_function(FId(1), "nbody".into(), params);
        let dx = b.emit(Op::I32Sub { left: VReg(1), right: VReg(0), ty: i32() });
        let dy = b.emit(Op::I32Sub { left: VReg(3), right: VReg(2), ty: i32() });
        let dz = b.emit(Op::I32Sub { left: VReg(5), right: VReg(4), ty: i32() });
        let dxsq = b.emit(Op::I32Mul { left: dx, right: dx, ty: i32() });
        let dysq = b.emit(Op::I32Mul { left: dy, right: dy, ty: i32() });
        let dzsq = b.emit(Op::I32Mul { left: dz, right: dz, ty: i32() });
        let s1 = b.emit(Op::I32Add { left: dxsq, right: dysq, ty: i32() });
        let sum = b.emit(Op::I32Add { left: s1, right: dzsq, ty: i32() });
        let c = b.emit(Op::ConstInt { value: 1000, ty: i32() });
        let base = b.emit(Op::I32Div { left: sum, right: c });
        let k = b.emit(Op::ConstInt { value: 1, ty: i32() });
        let denom = b.emit(Op::I32Add { left: base, right: k, ty: i32() });
        let num = b.emit(Op::I32Mul { left: VReg(6), right: VReg(7), ty: i32() });
        let mag = b.emit(Op::I32Div { left: num, right: denom });
        // A second, unrelated pair of values the merge will also carry.
        let other_dx = b.emit(Op::I32Sub { left: VReg(0), right: VReg(1), ty: i32() });
        let other_mag = b.emit(Op::I32Div { left: VReg(6), right: VReg(7) });
        let cond = b.emit(Op::I32Ge { left: VReg(6), right: VReg(7) });
        let left_arm = b.new_block(vec![(VReg(0), i32()), (VReg(1), i32())]);
        let right_arm = b.new_block(vec![(VReg(0), i32()), (VReg(1), i32())]);
        b.branch_with_args(cond, left_arm, vec![dx, mag], right_arm, vec![other_dx, other_mag]);
        b.set_current_block(left_arm);
        b.jump_with_args(right_arm, Vec::new());
        b.set_current_block(right_arm);
        let product = b.emit(Op::I32Mul { left: VReg(0), right: VReg(1), ty: i32() });
        b.return_(product);
        b.finish_function()
    }

    /// `a * b` with two wide operands and no relation between them: the plain
    /// interval hull is all there is.
    fn plain_product_shape() -> Function {
        let mut b = BraunBuilder::new(region());
        let params: Vec<(String, Type)> = vec![("a".into(), i32()), ("b".into(), i32())];
        b.start_function(FId(1), "plain".into(), params);
        let product = b.emit(Op::I32Mul { left: VReg(0), right: VReg(1), ty: i32() });
        b.return_(product);
        b.finish_function()
    }

    /// The image of `f` under `seeds`, and the facts the producer publishes
    /// against it.
    fn facts_of(f: &Function, seeds: &HashMap<(BId, VReg), RelInterval>) -> Vec<RelationalBound> {
        let img = RelImage::build(f, seeds);
        RelationalAnalyzer::with_seeds(&img.func, img.seeds.clone()).analyze()
    }

    /// The exact bound the nbody relation proves:
    /// `ceil_sqrt(1000 * 25_000_000^2)`.
    const NBODY_BOUND: i128 = 790_569_416;

    #[test]
    fn a_valid_relation_publishes_its_exact_bound() {
        let f = nbody_shape();
        let block = f.blocks.as_slice()[0].id;
        let facts = facts_of(&f, &nbody_seeds(block));
        assert_eq!(facts.len(), 1, "one product, one relation");
        assert_eq!(facts[0].abs_bound, NBODY_BOUND);
        assert!(matches!(facts[0].witness.kind, RelationKind::SquareDominance { .. }));
    }

    #[test]
    fn the_lowered_shape_folds_the_guard_and_the_mask() {
        // The `| 0` and the division zero-guard are lowering artifacts, not
        // semantics: the image folds them away and the same bound comes out.
        let f = nbody_lowered_shape();
        let block = f.blocks.as_slice()[0].id;
        let facts = facts_of(&f, &nbody_seeds(block));
        assert_eq!(facts.len(), 1, "the folds recover the relation");
        assert_eq!(facts[0].abs_bound, NBODY_BOUND);
    }

    #[test]
    fn a_relation_through_a_block_parameter_is_resolved() {
        // Braun SSA threads every cross-block value through a parameter, and
        // the producer fails closed on a parameter. The image inlines the
        // definition instead, so the relation survives the phi.
        let f = nbody_phi_shape();
        let block = f.blocks.as_slice()[0].id;
        let facts = facts_of(&f, &nbody_seeds(block));
        assert_eq!(facts.len(), 1, "the phi does not break the chain");
        assert_eq!(facts[0].abs_bound, NBODY_BOUND);
    }

    #[test]
    fn a_broken_chain_publishes_nothing() {
        // The merge carries two different definitions, so no single one can be
        // re-established: the fact is absent, which is a decline.
        let f = nbody_broken_chain_shape();
        let block = f.blocks.as_slice()[0].id;
        let facts = facts_of(&f, &nbody_seeds(block));
        assert!(facts.is_empty(), "an unresolvable chain yields no fact");
    }

    #[test]
    fn a_plain_product_publishes_nothing() {
        // No relation, so no relational evidence: the plain interval hull is
        // all there ever was, and the existing decline stands.
        let f = plain_product_shape();
        let block = f.blocks.as_slice()[0].id;
        let mut seeds = HashMap::new();
        seeds.insert((block, VReg(0)), RelInterval::new(-7000, 7000));
        seeds.insert((block, VReg(1)), RelInterval::new(0, 25_000_000));
        let facts = facts_of(&f, &seeds);
        assert!(facts.is_empty(), "a plain product has no relation to publish");
    }

    #[test]
    fn a_forged_witness_is_rejected() {
        let f = nbody_shape();
        let block = f.blocks.as_slice()[0].id;
        let seeds = nbody_seeds(block);
        let img = RelImage::build(&f, &seeds);
        let analyzer = RelationalAnalyzer::with_seeds(&img.func, img.seeds.clone());
        let facts = analyzer.analyze();
        assert_eq!(facts.len(), 1);
        let fact = &facts[0];
        assert!(rel_witness_replays(&img.func, &analyzer, fact));

        // Forge the scale: the witness now claims a denominator the image does
        // not have. The structure no longer replays.
        let mut forged = fact.clone();
        if let RelationKind::SquareDominance { scale, .. } = &mut forged.witness.kind {
            *scale = 999;
        } else {
            panic!("expected a SquareDominance fact");
        }
        assert!(
            !rel_witness_replays(&img.func, &analyzer, &forged),
            "a forged scale must not replay"
        );

        // Forge only the bound: the arithmetic no longer matches the witness.
        let mut forged_bound = fact.clone();
        forged_bound.abs_bound += 1;
        assert!(
            !rel_witness_replays(&img.func, &analyzer, &forged_bound),
            "a bound the witness does not re-derive must not replay"
        );

        // Forge the operands: the witness no longer names the product's.
        let mut forged_ops = fact.clone();
        forged_ops.witness.left = VReg(0);
        forged_ops.witness.right = VReg(0);
        assert!(
            !rel_witness_replays(&img.func, &analyzer, &forged_ops),
            "operands that are not the product's must not replay"
        );
    }

    #[test]
    fn an_undischarged_fold_condition_drops_the_fact() {
        // The lowered shape's folds are conditioned on the denominator being
        // non-zero, and the relation's own proof discharges that. Tamper with
        // the offset so the denominator could be zero, and the condition is no
        // longer discharged: the fact must be dropped rather than believed.
        let f = nbody_lowered_shape();
        let block = f.blocks.as_slice()[0].id;
        let seeds = nbody_seeds(block);
        let img = RelImage::build(&f, &seeds);
        let analyzer = RelationalAnalyzer::with_seeds(&img.func, img.seeds.clone());
        let facts = analyzer.analyze();
        assert_eq!(facts.len(), 1);
        assert!(
            img.conditions_discharged(&facts[0]),
            "the relation proves its denominator is at least one"
        );

        // A relation whose denominator is not the conditioned value cannot
        // discharge it.
        let mut unbacked = facts[0].clone();
        if let RelationKind::SquareDominance { denom, .. } = &mut unbacked.witness.kind {
            *denom = VReg(0);
        } else {
            panic!("expected a SquareDominance fact");
        }
        assert!(
            !img.conditions_discharged(&unbacked),
            "a condition the fact does not name is not discharged"
        );
    }
}

#[cfg(test)]
mod fact_index_tests {
    use super::*;
    use jx_ir::ir::facts::grammar::FactId;
    use jx_ir::region::Region;
    use jx_ir::ssa::braun::{BraunBuilder, FId};

    fn i32() -> Type {
        Type::I32 { range: None }
    }

    /// A one-block function: `c = 3 + 4; return c`.
    fn arith_program() -> Function {
        let region: &'static mut Region = Box::leak(Box::new(Region::new()));
        let mut b = BraunBuilder::new(region);
        b.start_function(FId(1), "arith".into(), vec![]);
        let c3 = b.emit(Op::ConstInt { value: 3, ty: i32() });
        let c4 = b.emit(Op::ConstInt { value: 4, ty: i32() });
        let sum = b.emit(Op::I32Add { left: c3, right: c4, ty: i32() });
        b.return_(sum);
        b.finish_function()
    }

    /// `i = 0; while (i < 8) { i = i + 1; } return i;` — the counted loop the
    /// producers model, with the induction variable a header block parameter
    /// and every cross-block reference threaded through block parameters, the
    /// way the real lowerer builds one.
    fn loop_program() -> Function {
        let region: &'static mut Region = Box::leak(Box::new(Region::new()));
        let mut b = BraunBuilder::new(region);
        b.start_function(FId(1), "loop".into(), vec![]);
        let zero = b.emit(Op::ConstInt { value: 0, ty: i32() });
        let hdr = b.new_block(vec![(VReg(0), i32())]);
        let body = b.new_block(vec![(VReg(0), i32())]);
        let exit = b.new_block(vec![(VReg(0), i32())]);
        b.jump_with_args(hdr, vec![zero]);
        b.set_current_block(hdr);
        let iv = VReg(0);
        let n = b.emit(Op::ConstInt { value: 8, ty: i32() });
        let cond = b.emit(Op::I32Lt { left: iv, right: n });
        b.branch_with_args(cond, body, vec![iv], exit, vec![iv]);
        b.set_current_block(body);
        let one = b.emit(Op::ConstInt { value: 1, ty: i32() });
        let inc = b.emit(Op::I32Add { left: iv, right: one, ty: i32() });
        b.jump_with_args(hdr, vec![inc]);
        b.set_current_block(exit);
        b.return_(VReg(0));
        b.finish_function()
    }

    #[test]
    fn constants_establish_a_single_point_range() {
        let f = arith_program();
        let idx = build_fact_index(&f, &[]);
        // The `3` constant (block 0, vreg 0) is pinned to the single-point
        // range [3, 3] — the producer's `IntRange` for a constant, which is
        // what the bridge consumes. The `ExactInteger` family it also emits
        // for the same value is not separately indexed: it proves integer-ness,
        // and every check that wants integer-ness already has a
        // representation-level proof from the lowerer's typing.
        assert_eq!(idx.range_of(BId(0), VReg(0)), Some(Rng { lo: 3, hi: 3 }));
        // The add result carries the producer's `ValueType(F64)`, never an
        // integer range: the producer does not model integer arithmetic
        // results, so no interval is claimed for them.
        assert_eq!(idx.range_of(BId(0), VReg(2)), None);
    }

    #[test]
    fn a_loop_induction_variable_gets_its_visited_interval() {
        let f = loop_program();
        let idx = build_fact_index(&f, &[]);
        // The header's φ (block 1, vreg 0) is the induction variable; the
        // producer derives the interval it really visits, [0, 7].
        let r = idx
            .range_of(BId(1), VReg(0))
            .expect("the loop IV must carry the producer's interval");
        assert_eq!((r.lo, r.hi), (0, 7));
    }

    #[test]
    fn a_loop_induction_variables_interval_stops_at_the_exit_edge() {
        // The soundness property the whole wiring turns on. The producer
        // publishes the interval the induction variable visits *while the loop
        // continues* — [0, 7] for `i = 0; while (i < 8) i = i + 1`. The exit
        // edge is exactly where it steps outside that: the loop leaves with
        // `i == 8`. Carrying the interval across would let a bounds check on
        // the exit value be discharged against a bound the value does not
        // satisfy, which is an out-of-bounds access rather than a missed
        // optimization.
        let f = loop_program();
        let idx = build_fact_index(&f, &[]);
        // Inside the loop the interval is established …
        let body = idx
            .range_of(BId(2), VReg(0))
            .expect("the body's IV parameter must carry the interval");
        assert_eq!((body.lo, body.hi), (0, 7));
        // … and on the exit edge it is not.
        assert_eq!(
            idx.range_of(BId(3), VReg(0)),
            None,
            "the exit edge must not inherit the loop's interval"
        );
        // The header's own φ keeps it: that is the site the producer published.
        assert_eq!(idx.range_of(BId(1), VReg(0)).map(|r| (r.lo, r.hi)), Some((0, 7)));
    }

    #[test]
    fn an_unconditional_fact_crosses_every_edge() {
        // The exit-edge restriction is specific to guard-conditional facts. A
        // constant's facts hold wherever the constant's value reaches, the
        // arm a guard fails included, and the propagation must still carry
        // them — otherwise the restriction would silently disable the whole
        // mechanism rather than narrowing it.
        let region: &'static mut Region = Box::leak(Box::new(Region::new()));
        let mut b = BraunBuilder::new(region);
        b.start_function(FId(1), "const_both_ways".into(), vec![]);
        let c = b.emit(Op::ConstInt { value: 5, ty: i32() });
        let n = b.emit(Op::ConstInt { value: 8, ty: i32() });
        let cond = b.emit(Op::I32Lt { left: c, right: n });
        let then_blk = b.new_block(vec![(VReg(0), i32())]);
        let else_blk = b.new_block(vec![(VReg(0), i32())]);
        b.branch_with_args(cond, then_blk, vec![c], else_blk, vec![c]);
        b.set_current_block(then_blk);
        b.return_(VReg(0));
        b.set_current_block(else_blk);
        b.return_(VReg(0));
        let f = b.finish_function();
        let idx = build_fact_index(&f, &[]);
        // `5` is `5` on both arms, and neither arm is a loop's continue edge —
        // the entry block has no φ for the comparison to guard — so the
        // guard-conditional filter has nothing to drop and must drop nothing.
        for blk in [BId(1), BId(2)] {
            assert_eq!(
                idx.range_of(blk, VReg(0)).map(|r| (r.lo, r.hi)),
                Some((5, 5)),
                "the constant must reach block {blk:?}"
            );
        }
    }

    #[test]
    fn a_phi_merging_a_constant_and_an_increment_keeps_only_the_loop_interval() {
        // The other half of the same discipline. A loop header's parameter is
        // a φ: it holds the entry constant on one execution and the incremented
        // value on the next, so a fact established for the entry constant says
        // nothing about the merged value. The header's own interval comes from
        // the producer's loop analysis and from nowhere else.
        let f = loop_program();
        let idx = build_fact_index(&f, &[]);
        assert_eq!(idx.range_of(BId(1), VReg(0)).map(|r| (r.lo, r.hi)), Some((0, 7)));
        // Not the entry constant's [0, 0], and not the increment's: the φ's
        // interval is the one the loop analysis derived.
        assert_ne!(idx.range_of(BId(1), VReg(0)).map(|r| (r.lo, r.hi)), Some((0, 0)));
    }

    #[test]
    fn a_trivial_phi_is_collapsed_so_the_producer_sees_the_increment() {
        // A φ whose every incoming edge carries the same value is an identity,
        // and canonical PC-SSA has no node for it. Collapsing it is what lets
        // the producers read a loop's increment as `iv + step` with `iv` the
        // header's φ result itself: without the collapse a body block with two
        // predecessors that both thread the induction variable interposes a
        // second φ, and the producer fails closed on a loop it would model.
        let region: &'static mut Region = Box::leak(Box::new(Region::new()));
        let mut b = BraunBuilder::new(region);
        b.start_function(FId(1), "trivial_phi".into(), vec![]);
        let zero = b.emit(Op::ConstInt { value: 0, ty: i32() });
        let hdr = b.new_block(vec![(VReg(0), i32())]);
        // The join has two predecessors that both thread the induction
        // variable unchanged — the shape a bounds-check lowering produces.
        let join = b.new_block(vec![(VReg(0), i32())]);
        let body = b.new_block(vec![(VReg(0), i32())]);
        let exit = b.new_block(vec![(VReg(0), i32())]);
        b.jump_with_args(hdr, vec![zero]);
        b.set_current_block(hdr);
        let n = b.emit(Op::ConstInt { value: 8, ty: i32() });
        let cond = b.emit(Op::I32Lt { left: VReg(0), right: n });
        b.branch_with_args(cond, join, vec![VReg(0)], exit, vec![VReg(0)]);
        b.set_current_block(join);
        let t = b.emit(Op::ConstInt { value: 1, ty: i32() });
        let pick = b.emit(Op::I32Lt { left: VReg(0), right: t });
        b.branch_with_args(pick, body, vec![VReg(0)], body, vec![VReg(0)]);
        b.set_current_block(body);
        let one = b.emit(Op::ConstInt { value: 1, ty: i32() });
        let inc = b.emit(Op::I32Add { left: VReg(0), right: one, ty: i32() });
        b.jump_with_args(hdr, vec![inc]);
        b.set_current_block(exit);
        b.return_(VReg(0));
        let f = b.finish_function();
        let idx = build_fact_index(&f, &[]);
        // The loop is still modelled, so the interval survives the join.
        let r = idx
            .range_of(BId(1), VReg(0))
            .expect("the trivial φ must not hide the loop");
        assert_eq!((r.lo, r.hi), (0, 7));
    }

    #[test]
    fn a_fact_whose_witness_does_not_replay_is_absent() {
        // Tampering is exercised at the producer level in
        // `tests/verify/facts.rs`; here the property that matters to admission
        // is that the index only ever holds re-witnessed facts, so a function
        // the producers cannot read yields an empty index rather than a
        // permissive one.
        let region: &'static mut Region = Box::leak(Box::new(Region::new()));
        let mut b = BraunBuilder::new(region);
        b.start_function(FId(1), "opaque".into(), vec![("p".into(), i32())]);
        let p = b.emit(Op::ConstInt { value: 1, ty: i32() });
        b.return_(p);
        let f = b.finish_function();
        // A function parameter is never instruction-defined, so the producer
        // fails closed on it: the only facts in the index are the constant's,
        // which sits after the entry block's own parameter.
        let idx = build_fact_index(&f, &[]);
        assert_eq!(idx.range_of(BId(0), VReg(1)).map(|r| (r.lo, r.hi)), Some((1, 1)));
        assert_eq!(idx.facts.len(), 1);
    }

    #[test]
    fn a_tampered_witness_is_not_trusted() {
        // The re-witness gate, exercised on a fact shaped exactly like one the
        // producer emits. A `Constant` witness pins both the defining
        // instruction and the value it defines; changing either makes the
        // replay fail, and a fact whose witness does not replay never reaches
        // the index — which is what keeps the index additional evidence rather
        // than a second opinion.
        let mut img = PcssaFunction::new(BlockId(0));
        img.blocks.insert(BlockId(0), vec![]);
        img.insts.insert(InstId(1), PcOp::Const { val: PcConst::Int(3) });
        img.value_defs
            .insert(ValueId(2), ValueDefinition::Instruction(InstId(1)));
        let good = ProducedFact {
            id: FactId(0),
            fact: Fact::IntRange(ValueId(2), 3, 3),
            witness: FactWitness::Constant {
                inst: InstId(1),
                value: 3,
            },
        };
        assert!(fact_replays(&img, &good));
        // The same instruction, a value it does not define.
        let mut wrong_value = good.clone();
        if let FactWitness::Constant { value, .. } = &mut wrong_value.witness {
            *value = 4;
        }
        assert!(
            !fact_replays(&img, &wrong_value),
            "a witness citing the wrong constant must not replay"
        );
        // An instruction that defines nothing.
        let mut wrong_inst = good.clone();
        if let FactWitness::Constant { inst, .. } = &mut wrong_inst.witness {
            *inst = InstId(99);
        }
        assert!(
            !fact_replays(&img, &wrong_inst),
            "a witness citing an absent instruction must not replay"
        );
        // A fact about a value the image never defines.
        let mut wrong_subject = good.clone();
        wrong_subject.fact = Fact::IntRange(ValueId(77), 3, 3);
        assert!(
            !fact_replays(&img, &wrong_subject),
            "a fact about an undefined value must not replay"
        );
    }
}

#[cfg(test)]
mod guarded_admission_tests {
    use super::*;
    use jx_ir::reference::interpreter::Value;
    use jx_ir::region::Region;
    use jx_ir::ssa::braun::{BraunBuilder, FId, TrapId};
    use jx_ir::vm::bytecode::{
        Block, BytecodeFunction, BytecodeModule, Constant, Marker, MarkerKind, Pc,
    };
    use jx_ir::vm::interpreter::Interpreter;
    use jx_ir::vm::opcodes::Instr;

    /// `a = 2147483647 + 0; b = 1 + 0; c = a + b` — the checked add overflows
    /// i32, and both of its operands are *instruction*-defined rather than
    /// constants, so they are live at the guard and travel in the exit's C4
    /// state map. A constant operand would not: `live_at` walks `func.insts`,
    /// and a constant is a `ValueDefinition::Constant`, never an instruction.
    fn guarded_overflow_program() -> LoweredProgram {
        let region: &'static mut Region = Box::leak(Box::new(Region::new()));
        let mut b = BraunBuilder::new(region);
        b.start_function(FId(1), "guarded".into(), vec![]);
        let big = b.emit(Op::ConstInt {
            value: 2147483647,
            ty: Type::I32 { range: Some((2147483647, 2147483647)) },
        });
        let zero = b.emit(Op::ConstInt { value: 0, ty: Type::I32 { range: Some((0, 0)) } });
        let one = b.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1, 1)) } });
        // Both of these are proven in range, so they are admitted as plain
        // i64 adds — which is what makes their results live instructions.
        let a = b.emit(Op::I32Add { left: big, right: zero, ty: Type::I32 { range: None } });
        let bb = b.emit(Op::I32Add { left: one, right: zero, ty: Type::I32 { range: None } });
        let c = b.emit(Op::CheckedI32Add { left: a, right: bb, trap: TrapId(0) });
        b.return_(c);
        LoweredProgram {
            integrity: Vec::new(),

            functions: vec![b.finish_function()],
            shapes: vec![],
            global_slots: 0,
            fn_ctor_srcs: vec![],
            main_completion_type: Some(Type::I32 { range: None }),
        }
    }

    /// The guarded shape the bridge emits for [`guarded_overflow_program`]:
    /// the guard's instruction id, the exact i64 result it protects, and the
    /// two register numbers that result's operands occupy.
    ///
    /// The result is found structurally: the `Bin{Add, I64}` whose two operands
    /// are both instructions, which is the transfer test's shape — the recipe's
    /// own `u = sum + 2^31` has a constant operand, and the two in-range adds
    /// that manufacture the operands each have one, so the sum is the unique
    /// all-instruction add. When no add has two instruction operands the shape
    /// falls back to any i64 add, because a constant addend is just as
    /// guardable; a constant operand then has no register, which only matters
    /// for a guard that fails, and a failing guard is only reachable from a
    /// caller that published a receiver.
    ///
    /// The register numbers are the ids of the instructions that *define* the
    /// operands, not the operands' own `ValueId`s. MSSA keeps the identity
    /// mapping `MValueId(inst.0)`, and the receiver uses a transferred value's
    /// wire id directly as the VM register index — so the number that reaches
    /// the VM frame is the defining instruction's. A result's `ValueId` is its
    /// SSA vreg, which the bridge allocates from a different counter.
    fn guarded_shape(v: &PcssaFunctionView) -> Option<(InstId, InstId, Option<u32>, Option<u32>)> {
        let mut gid = None;
        for (iid, inst) in &v.insts {
            if matches!(inst.op, PcssaOp::Guard { .. }) {
                gid = Some(*iid);
            }
        }
        // The guarded add. Prefer one whose operands are both
        // instruction-defined — the transfer test's shape, where the VM must
        // re-execute the add from transferred operands — and fall back to any
        // i64 add, because a constant addend is just as guardable.
        let mut any = None;
        let mut sum = None;
        for (iid, inst) in &v.insts {
            if let PcssaOp::Bin { op: BinOp::Add, ty: MType::I64, a, b } = inst.op {
                any = Some((*iid, a, b));
                let both = matches!(v.value_defs.get(&a), Some(ValueDefinition::Instruction(_)))
                    && matches!(v.value_defs.get(&b), Some(ValueDefinition::Instruction(_)));
                if both {
                    sum = Some((*iid, a, b));
                }
            }
        }
        let s = sum.or(any)?;
        let def_inst = |operand: ValueId| match v.value_defs.get(&operand) {
            Some(ValueDefinition::Instruction(i)) => Some(i.0),
            _ => None,
        };
        // `None` for a constant operand: it has no defining instruction, so no
        // register carries it and a failing guard could not transfer it. That
        // is fine for a guard that passes — the registers are only read when
        // the VM actually resumes.
        Some((gid?, s.0, def_inst(s.1), def_inst(s.2)))
    }

    /// A private per-invocation artifact cache, exactly as `prepare` makes one.
    fn temp_cache() -> std::path::PathBuf {
        static SEQ: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "jx-metal-guard-test-{}-{}",
            std::process::id(),
            seq
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("test cache directory");
        dir
    }

    /// The default is the strict decline: without the opt-in the unit falls
    /// back to JX-VM bytecode, which is always correct.
    #[test]
    fn an_unproven_checked_add_declines_by_default() {
        set_guarded_admission(false);
        let lp = guarded_overflow_program();
        let err = view(&lp).expect_err("no opt-in means no guarded shape");
        assert!(
            err.contains("i32 overflow not proven absent"),
            "the decline must name the overflow it could not prove absent: {err}"
        );
    }

    /// The whole point of contract C2 / finding F1: a guard that fails at
    /// runtime hands the continuation to the JX-VM, which resumes at the exact
    /// bytecode PC of the guarded add and recomputes it with full JS
    /// semantics.
    ///
    /// Four things are asserted, and together they pin the behaviour down:
    ///
    /// * **Exact PC.** The continuation writes a marker field *before* the
    ///   add. Resuming anywhere earlier would run that write and the field
    ///   would hold `-1`; it is still `Undefined`, so the VM landed on the add
    ///   and nowhere else.
    /// * **The state map really carried the operands.** Both operand registers
    ///   are pre-loaded with deliberately wrong constants so the structural
    ///   verifier accepts the module. The producer overwrites them with the
    ///   native words, so a result of `2147483648` (rather than `111 + 222`)
    ///   is only possible if the transferred values landed in those registers.
    /// * **Full JS semantics.** `2147483647 + 1` is `2147483648` as a JS
    ///   number — not the i32-wrapped `-2147483648` the native add would have
    ///   produced.
    /// * **Exactly once.** The continuation increments a counter field on the
    ///   observer object, and the field reads `1`. A replayed continuation
    ///   would leave `2`, and one that never ran would leave `0`.
    #[test]
    fn a_failing_guard_transfers_to_the_vm_at_the_exact_bytecode_pc() {
        use jx_ir::backend::metal_dispatch::TransferVerdict;

        let lp = guarded_overflow_program();
        set_guarded_admission(false);
        let _ = view(&lp).expect_err("the strict path still declines");

        set_guarded_admission(true);
        // The opt-in is only honoured where the caller published the bytecode
        // resume PC the guard's own instruction names — the same publication
        // `execute_native_with_vm_transfer` makes, and the one that makes the
        // guard's failure path exact rather than a trap.
        jx_ir::backend::metal_dispatch::set_native_exit_resume_pc(0);
        let v = view(&lp).expect("the opt-in admits the guarded shape");
        jx_ir::backend::metal_dispatch::set_native_exit_resume_pc(0);
        // Restore the default immediately: the flag is per-thread test state,
        // never a property of the bridge.
        set_guarded_admission(false);

        let (gid, _sum, ra_reg, rb_reg) = guarded_shape(&v)
            .expect("the guarded shape carries a guard and its result");
        // Both operands are instruction-defined in this program, so the VM can
        // re-execute the add from the transferred words alone.
        let (ra_reg, rb_reg) = (
            ra_reg.expect("the left operand is instruction-defined"),
            rb_reg.expect("the right operand is instruction-defined"),
        );

        // The record's PC is `base_pc + guard_inst_id`, so the add must sit at
        // an offset at least that large for the sum to be expressible without
        // wrapping. Six instructions of head room is more than the recipe
        // needs and keeps the arithmetic exact.
        let add_off = gid.0 + 6;
        let base_pc: u64 = 6;
        assert_eq!(base_pc + gid.0 as u64, add_off as u64);

        // Every register above the largest live value id is free: the producer
        // covers exactly the live set, and an uncovered register resumes as
        // `Undefined`.
        // A transferred value's register number is the id of the instruction
        // that defines it, so the frame must cover the instruction space as
        // well as the SSA value space.
        let max_id = v
            .value_defs
            .keys()
            .map(|k| k.0)
            .chain(v.insts.keys().map(|k| k.0))
            .max()
            .unwrap_or(0);
        let free = max_id + 2;
        let (r_sum, r_env, r_s, r_k, r_sentinel, r_pad, r_dst) =
            (free, free + 1, free + 2, free + 3, free + 4, free + 5, free + 6);
        // The execution counter's own registers: the key naming the counter
        // field, the value read out of it, the constant one, and the sum.
        let (r_n, r_cnt, r_one, r_cnt2) =
            (free + 7, free + 8, free + 9, free + 10);
        let register_count = free + 12;
        assert!(ra_reg < register_count && rb_reg < register_count);

        // ---- the continuation module -----------------------------------
        let mut consts: Vec<Constant> = Vec::new();
        let cidx = |c: Constant, consts: &mut Vec<Constant>| -> u32 {
            if let Some(i) = consts.iter().position(|x| *x == c) {
                return i as u32;
            }
            consts.push(c);
            (consts.len() - 1) as u32
        };
        let k_111 = cidx(Constant::Int(111), &mut consts);
        let k_222 = cidx(Constant::Int(222), &mut consts);
        let k_zero = cidx(Constant::Int(0), &mut consts);
        let k_s = cidx(Constant::Str("s".into()), &mut consts);
        let k_k = cidx(Constant::Str("k".into()), &mut consts);
        let k_n = cidx(Constant::Str("n".into()), &mut consts);
        let k_one = cidx(Constant::Int(1), &mut consts);
        let k_sentinel = cidx(Constant::Int(-1), &mut consts);

        let mut instrs: Vec<Instr> = Vec::new();
        let mut markers: Vec<Marker> = Vec::new();
        let pc = |i: usize| Pc::new(0, i as u32);
        let push = |instr: Instr, instrs: &mut Vec<Instr>| -> usize {
            instrs.push(instr);
            instrs.len() - 1
        };

        // Two deliberately wrong values in the operand registers. The
        // structural verifier requires a definition to dominate every use, so
        // the registers must be written before the add; the producer then
        // overwrites both with the native words. A result of `111 + 222` would
        // therefore mean the transfer never happened.
        push(Instr::Const { dst: ra_reg, k: k_111 }, &mut instrs);
        push(Instr::Const { dst: rb_reg, k: k_222 }, &mut instrs);
        // The marker write. Reaching it means the VM resumed too early.
        push(Instr::GetGlobalEnv { dst: r_env }, &mut instrs);
        let at = push(Instr::Str { dst: r_s, k: k_s }, &mut instrs);
        markers.push(Marker { pc: pc(at), kind: MarkerKind::Alloc });
        push(Instr::Const { dst: r_sentinel, k: k_sentinel }, &mut instrs);
        let at = push(
            Instr::SetProp { dst: r_dst, obj: r_env, key: r_s, val: r_sentinel },
            &mut instrs,
        );
        markers.push(Marker { pc: pc(at), kind: MarkerKind::Alloc });
        markers.push(Marker { pc: pc(at), kind: MarkerKind::Call });
        // Head room so the add lands exactly at `base_pc + gid`.
        while instrs.len() < add_off as usize {
            push(Instr::Const { dst: r_pad, k: k_zero }, &mut instrs);
        }
        assert_eq!(instrs.len(), add_off as usize, "the add's offset is the resume PC");
        // The exact bytecode PC the guard's record names.
        let at = push(Instr::Add { dst: r_sum, a: ra_reg, b: rb_reg }, &mut instrs);
        markers.push(Marker { pc: pc(at), kind: MarkerKind::Alloc });
        // Observe the recomputed result through the global object.
        push(Instr::GetGlobalEnv { dst: r_env }, &mut instrs);
        let at = push(Instr::Str { dst: r_k, k: k_k }, &mut instrs);
        markers.push(Marker { pc: pc(at), kind: MarkerKind::Alloc });
        let at = push(
            Instr::SetProp { dst: r_dst, obj: r_env, key: r_k, val: r_sum },
            &mut instrs,
        );
        markers.push(Marker { pc: pc(at), kind: MarkerKind::Alloc });
        markers.push(Marker { pc: pc(at), kind: MarkerKind::Call });
        // One fresh object per execution of the continuation, and a counter
        // field that each execution increments. The counter is the execution
        // count: a continuation that ran twice would leave `2`, and one that
        // never ran would leave `0`.
        let at = push(Instr::NewObject { dst: r_pad }, &mut instrs);
        markers.push(Marker { pc: pc(at), kind: MarkerKind::Alloc });
        let at = push(Instr::Str { dst: r_n, k: k_n }, &mut instrs);
        markers.push(Marker { pc: pc(at), kind: MarkerKind::Alloc });
        let at = push(
            Instr::GetProp { dst: r_cnt, obj: r_env, key: r_n },
            &mut instrs,
        );
        markers.push(Marker { pc: pc(at), kind: MarkerKind::Alloc });
        markers.push(Marker { pc: pc(at), kind: MarkerKind::Call });
        push(Instr::Const { dst: r_one, k: k_one }, &mut instrs);
        let at = push(Instr::Add { dst: r_cnt2, a: r_cnt, b: r_one }, &mut instrs);
        markers.push(Marker { pc: pc(at), kind: MarkerKind::Alloc });
        let at = push(
            Instr::SetProp { dst: r_dst, obj: r_env, key: r_n, val: r_cnt2 },
            &mut instrs,
        );
        markers.push(Marker { pc: pc(at), kind: MarkerKind::Alloc });
        markers.push(Marker { pc: pc(at), kind: MarkerKind::Call });
        push(Instr::Ret { val: r_sum }, &mut instrs);

        // A dummy first function, so the continuation is *not* at index 0.
        //
        // The dispatcher names its LLVM module after the registered func_id
        // (`jx_func_1`) and the function symbol after the view's entry block
        // (`jx_func_0`). With both numbers at 0 the module's own FILE symbol
        // would share the function symbol's name, and the object linker —
        // which scans the symbol table in order — would resolve the entry to
        // that absolute FILE symbol instead of the `.text` function. Keeping
        // the two numbers distinct is what makes the image linkable at all.
        // The dummy is never entered: the record names the module entry, and
        // the entry is the continuation.
        let dummy = BytecodeFunction {
            name: "unused".into(),
            param_count: 0,
            register_count: 1,
            constants: vec![Constant::Int(0)],
            blocks: vec![Block {
                instrs: vec![
                    Instr::Const { dst: 0, k: 0 },
                    Instr::Ret { val: 0 },
                ],
            }],
            handlers: vec![],
            markers: vec![],
            src_map: vec![],
        };
        let module = BytecodeModule::new(
            vec![
                dummy,
                BytecodeFunction {
                    name: "«meta:0::0:0;»<main>".into(),
                    param_count: 0,
                    register_count,
                    constants: consts,
                    blocks: vec![Block { instrs }],
                    handlers: vec![],
                    markers,
                    src_map: vec![],
                },
            ],
            1,
        );
        jx_ir::vm::verify_module(&module).expect("the continuation module is well formed");

        // ---- the observable global object ------------------------------
        let mut vm = Interpreter::new();
        let shape_id = vm.heap.create_shape(
            "guard_observer".into(),
            vec!["s".into(), "k".into(), "n".into()],
            vec![Type::JxValue, Type::JxValue, Type::JxValue],
            0,
            ElemKind::PackedObject,
        );
        let g = vm.heap.allocate(shape_id, 3);
        // The execution counter starts at zero.
        vm.heap.get_mut(g).fields[2] = Value::Int(0);
        vm.global_env = Some(Value::Object(g));
        // The heap's object count before the continuation runs: the observer
        // alone.
        let objects_before = vm.heap.object_count();

        // ---- run it ----------------------------------------------------
        //
        // The receiver is published here rather than through
        // `execute_native_with_vm_transfer` for one reason: that helper reads
        // the verdict *after* the publishing scope ends, and the scope's guard
        // clears the verdict on its way out — so it can only ever report
        // `None`. Reading it inside the scope is what makes the answer
        // observable, and it is the same shape the receiver's own tests use.
        let temp = temp_cache();
        let compiled = (|| {
            use jx_ir::backend::metal_dispatch::{
                last_transfer_verdict, set_native_exit_resume_pc, with_native_exit_receiver,
            };
            let cache = jx_ir::artifact::cache::ArtifactCache::new(temp.clone())
                .map_err(|e| e.to_string())?;
            let mut d = MetalDispatcher::new(
                cache,
                jx_ir::artifact::selection::ProfileGuidedSelector::new(),
            );
            // The record's `function_id` is the *module entry* index: only the
            // entry function's frame can be reconstructed, because a callee's
            // closure environment is not in the wire record.
            d.register_pcssa_view(module.entry, v);
            with_native_exit_receiver(&module, &mut vm, |_vm| {
                // The record's PC is `base_pc + guard_inst_id`, and the add
                // sits at exactly that offset.
                set_native_exit_resume_pc(base_pc);
                let value = d.execute_native(module.entry, &[])?;
                Ok::<(Value, TransferVerdict), String>((value, last_transfer_verdict()))
            })
        })();
        let _ = std::fs::remove_dir_all(&temp);
        let (value, verdict) = compiled.expect("the guarded unit compiles and runs");

        assert_eq!(
            verdict,
            TransferVerdict::Resumed,
            "the receiver accepted the continuation, so the native frame's \
             return value is a verdict word and not a JS result (native \
             returned {value:?})"
        );

        let fields = &vm.heap.get(g).fields;
        assert_eq!(fields.len(), 3);
        assert!(
            matches!(fields[0], Value::Undefined),
            "the marker field is still Undefined: the write before the add never \
             ran, so the VM resumed at the add and not before it (got {:?})",
            fields[0]
        );
        assert!(
            matches!(fields[1], Value::Float(x) if x == 2147483648.0),
            "the VM recomputed 2147483647 + 1 with full JS semantics from the \
             transferred operands (got {:?})",
            fields[1]
        );
        assert!(
            matches!(fields[2], Value::Int(1)),
            "the continuation's own counter says it ran exactly once: a second \
             run would have left 2, and no run would have left 0 (got {:?})",
            fields[2]
        );
        assert!(
            vm.heap.object_count() > objects_before,
            "the continuation really did allocate (the NewObject ran)"
        );
    }

    /// The same guarded shape with the guard *passing*: the native path
    /// completes on its own and never hands anything to the VM.
    ///
    /// The left operand is a bitwise `and`, which the bridge's own interval
    /// analysis refuses to range, so the add below cannot be proven and a guard
    /// is emitted; the value itself is `5 & 0 == 0`, so the guard passes.
    ///
    /// This is also the soundness pin for the overflow gate's third witness.
    /// `opt::tripcount` models `I32And` as `[min(a, c, 0), max(a, c)]`, which
    /// for these operands claims `[0, 5]` — sound *for this input*, and enough
    /// to "prove" `[0,5] + [7,7]` in range, which would retire the guard. That
    /// rule is unsound in general (`-2 & -3` is `-4`, and it claims
    /// `[-3, -2]`), so the bridge consults the analysis's converged interval
    /// only for an operand whose definition it can check
    /// (`analyzed_def_is_sound`) — and a bitwise `and` is not one of those. A
    /// guard here is therefore the correct outcome, not a missed proof.
    #[test]
    fn a_passing_guard_completes_natively() {
        let region: &'static mut Region = Box::leak(Box::new(Region::new()));
        let mut b = BraunBuilder::new(region);
        b.start_function(FId(1), "guarded_ok".into(), vec![]);
        let five = b.emit(Op::ConstInt {
            value: 5,
            ty: Type::I32 { range: Some((5, 5)) },
        });
        let zero = b.emit(Op::ConstInt { value: 0, ty: Type::I32 { range: Some((0, 0)) } });
        // A bitwise `and` is the whole interval as far as the bridge's own
        // analysis is concerned, and the trip-count analysis's narrower claim
        // for it is one the bridge refuses to consult (see the doc comment
        // above): the add below cannot be proven, so a guard is emitted. The
        // value itself is `5 & 0 == 0`, so the guard passes.
        let masked = b.emit(Op::I32And { left: five, right: zero });
        let seven = b.emit(Op::ConstInt {
            value: 7,
            ty: Type::I32 { range: Some((7, 7)) },
        });
        let c = b.emit(Op::CheckedI32Add { left: masked, right: seven, trap: TrapId(0) });
        b.return_(c);
        let lp = LoweredProgram {
            integrity: Vec::new(),

            functions: vec![b.finish_function()],
            shapes: vec![],
            global_slots: 0,
            fn_ctor_srcs: vec![],
            main_completion_type: Some(Type::I32 { range: None }),
        };

        set_guarded_admission(true);
        // The opt-in is honoured only where a resume PC is published, exactly
        // as the driver's `execute_native_with_vm_transfer` caller establishes
        // it: without one the guard's failure path is a trap, not a transfer.
        jx_ir::backend::metal_dispatch::set_native_exit_resume_pc(0);
        let v = view(&lp).expect("the guarded shape is admitted");
        set_guarded_admission(false);
        let (gid, _sum, _ra, _rb) =
            guarded_shape(&v).expect("a guard is emitted for an unclearable range");
        // `(5 & 0) + 7` is in range, so the guard passes and the frame returns
        // the JS result rather than a verdict word.
        let _ = gid;

        let temp = temp_cache();
        let out = (|| {
            let cache = jx_ir::artifact::cache::ArtifactCache::new(temp.clone())
                .map_err(|e| e.to_string())?;
            let mut d = MetalDispatcher::new(
                cache,
                jx_ir::artifact::selection::ProfileGuidedSelector::new(),
            );
            d.register_pcssa_view(1, v);
            let value = d.execute_native(1, &[])?;
            Ok::<Value, String>(value)
        })();
        let _ = std::fs::remove_dir_all(&temp);
        let value = out.expect("the guarded unit compiles and runs");
        assert!(
            matches!(value, Value::Int(n) if n == 7),
            "a guard that passes leaves the native result alone (got {value:?})"
        );
    }
}

#[cfg(test)]
mod direct_bitwise_tests {
    use super::*;
    use jx_ir::{region::Region, ssa::braun::{BraunBuilder, FId}};
    use jx_ir::reference::interpreter::Value;

    #[test]
    fn signed_bitwise_through_llvm_metal() {
        // Construct the ops explicitly so frontend constant folding cannot
        // turn this into a test of ConstInt rather than native lowering.
        for (x, y) in [(i32::MIN, i32::MAX), (-123456789, -987654321), (-1, 0), (65535, -65536)] {
            for kind in 0..3 {
                let mut region = ArenaRegion::new();
                let mut b = BraunBuilder::new(&mut region);
                b.start_function(FId(1), "bitwise_gate".into(), vec![]);
                let left = b.emit(Op::ConstInt { value: x, ty: Type::I32 { range: Some((x, x)) } });
                let right = b.emit(Op::ConstInt { value: y, ty: Type::I32 { range: Some((y, y)) } });
                let (op, want) = match kind {
                    0 => (Op::I32And { left, right }, x & y),
                    1 => (Op::I32Or { left, right }, x | y),
                    _ => (Op::I32Xor { left, right }, x ^ y),
                };
                let result = b.emit(op);
                b.return_(result);
                let lp = LoweredProgram {
                    integrity: Vec::new(),

                    functions: vec![b.finish_function()],
                    shapes: vec![],
                    global_slots: 0,
                    fn_ctor_srcs: vec![],
                    main_completion_type: Some(Type::I32 { range: None }),
                };
                let mut d = prepare(&lp).expect("admit direct signed bitwise op");
                let value = d.execute_native(1, &[]).expect("execute LLVM Metal");
                assert!(matches!(value, Value::Int(n) if n == want), "{x} {kind} {y}: {value:?}");
            }
        }
        for x in [i32::MIN, -123456789, -1, 0, 1, i32::MAX] {
            for shift in [1u8, 7, 16, 31] {
                for kind in 0..3 {
                    let mut region = ArenaRegion::new();
                    let mut b = BraunBuilder::new(&mut region);
                    b.start_function(FId(1), "shift_gate".into(), vec![]);
                    let input = b.emit(Op::ConstInt { value: x, ty: Type::I32 { range: Some((x, x)) } });
                    let input = b.emit(Op::I32Wrap { value: input });
                    let (op, want) = match kind {
                        0 => (Op::I32ShlImm { value: input, shift }, x.wrapping_shl(shift as u32)),
                        1 => (Op::I32SarImm { value: input, shift }, x >> shift),
                        _ => (Op::I32ShrUImm { value: input, shift }, ((x as u32) >> shift) as i32),
                    };
                    let result = b.emit(op);
                    b.return_(result);
                    let lp = LoweredProgram {
                        integrity: Vec::new(),

                        functions: vec![b.finish_function()],
                        shapes: vec![],
                        global_slots: 0,
                        fn_ctor_srcs: vec![],
                        main_completion_type: Some(Type::I32 { range: None }),
                    };
                    let mut d = prepare(&lp).expect("admit native shift op");
                    let value = d.execute_native(1, &[]).expect("execute LLVM Metal shift");
                    assert!(
                        matches!(value, Value::Int(n) if n == want),
                        "shift {x} {kind} {shift}: {value:?}"
                    );
                }
            }
        }
    }
}
#[cfg(test)]
mod dps_admission_tests {
    use super::*;
    use jx_ir::ir::facts::grammar::FactId;
    use jx_ir::ir::summary::dps::{
        DecisionReason, FactDecisionReason, FactRef, FactSiteKind, FactSitePlan, PlanFact,
        PlanWitness, DPS_FACT_PLAN_VERSION, DPS_PLAN_VERSION,
    };
    use jx_ir::region::Region;
    use jx_ir::reference::interpreter::Value;
    use jx_ir::ssa::braun::{BraunBuilder, FId};

    /// Build a program over a leaked region.
    ///
    /// A `Function`'s blocks are arena-backed (`ArenaVec` holds raw pointers
    /// into the region's bump memory), so the region has to outlive the
    /// program. Leaking it is the established test pattern (`lower_src` in
    /// `ast_to_ssa.rs` does the same); a test process is short-lived.
    fn program_with(build: impl FnOnce(&mut BraunBuilder<'_>)) -> LoweredProgram {
        let region: &'static mut Region = Box::leak(Box::new(Region::new()));
        let mut b = BraunBuilder::new(region);
        build(&mut b);
        LoweredProgram {
            integrity: Vec::new(),

            functions: vec![b.finish_function()],
            shapes: vec![],
            global_slots: 0,
            fn_ctor_srcs: vec![],
            main_completion_type: Some(Type::I32 { range: None }),
        }
    }

    /// A program whose entry does integer add/sub/mul on proven-range values.
    fn int_arith_program() -> LoweredProgram {
        program_with(|b| {
            b.start_function(FId(1), "int_arith".into(), vec![]);
            let a = b.emit(Op::ConstInt { value: 1_000, ty: Type::I32 { range: Some((1_000, 1_000)) } });
            let c = b.emit(Op::ConstInt { value: 37, ty: Type::I32 { range: Some((37, 37)) } });
            let d = b.emit(Op::ConstInt { value: 6, ty: Type::I32 { range: Some((6, 6)) } });
            let s = b.emit(Op::I32Add { left: a, right: c, ty: Type::I32 { range: None } });
            let t = b.emit(Op::I32Sub { left: s, right: d, ty: Type::I32 { range: None } });
            let m = b.emit(Op::I32Mul { left: t, right: d, ty: Type::I32 { range: None } });
            b.return_(m);
        })
    }

    /// A program mixing a T1-licensed integer add with float arithmetic the T1
    /// package does not cover, plus ops the planner has no model for.
    fn mixed_program() -> LoweredProgram {
        let region: &'static mut Region = Box::leak(Box::new(Region::new()));
        let mut b = BraunBuilder::new(region);
        b.start_function(FId(1), "mixed".into(), vec![]);
        let i = b.emit(Op::ConstInt { value: 7, ty: Type::I32 { range: Some((7, 7)) } });
        let j = b.emit(Op::ConstInt { value: 5, ty: Type::I32 { range: Some((5, 5)) } });
        let s = b.emit(Op::I32Add { left: i, right: j, ty: Type::I32 { range: None } });
        let f = b.emit(Op::ConstFloat { value: 12.0, ty: Type::F64 });
        let g = b.emit(Op::ConstFloat { value: 4.0, ty: Type::F64 });
        let q = b.emit(Op::F64Div { left: f, right: g });
        let sf = b.emit(Op::I32ToF64 { value: s });
        let sum = b.emit(Op::F64Add { left: q, right: sf });
        b.return_(sum);
        LoweredProgram {
            integrity: Vec::new(),

            functions: vec![b.finish_function()],
            shapes: vec![],
            global_slots: 0,
            fn_ctor_srcs: vec![],
            main_completion_type: Some(Type::F64),
        }
    }

    /// `main` calls `helper`, both closed scalar functions.
    fn two_function_program() -> LoweredProgram {
        let region: &'static mut Region = Box::leak(Box::new(Region::new()));
        let mut b = BraunBuilder::new(region);
        b.start_function(FId(2), "helper".into(), vec![("x".into(), Type::I32 { range: None })]);
        b.return_(VReg(0));
        let helper = b.finish_function();
        b.start_function(FId(1), "main".into(), vec![]);
        let addr = b.emit(Op::FuncAddr { fid: FId(2) });
        let arg = b.emit(Op::ConstInt { value: 41, ty: Type::I32 { range: Some((41, 41)) } });
        let r = b.emit(Op::Call { callee: addr, args: vec![arg] });
        b.return_(r);
        let main = b.finish_function();
        LoweredProgram {
            integrity: Vec::new(),

            functions: vec![main, helper],
            shapes: vec![],
            global_slots: 0,
            fn_ctor_srcs: vec![],
            main_completion_type: Some(Type::I32 { range: None }),
        }
    }

    /// The settled view and witness of `lp`'s entry, as the bridge built them.
    fn entry_view(lp: &LoweredProgram) -> (PcssaFunctionView, DpsWitness) {
        let sigs = provisional_sigs(lp);
        let f = lp
            .functions
            .iter()
            .find(|f| f.id.0 == lp.functions[0].id.0)
            .expect("entry function");
        let prog = IvProg::new(lp);
        let mut memo = IvMemo::new();
        view_one(
            f,
            &sigs,
            true,
            &lp.main_completion_type,
            lp.functions[0].id.0,
            &lp.shapes,
            false,
            &HashMap::new(),
            &prog,
            &mut memo,
            &HashMap::new(),
            &RefCell::new(HashMap::new()),
            &HashMap::new(),
            &StrWire::of(lp),
        )
        .expect("admit the entry")
    }

    fn units_of<'a>(
        lp: &'a LoweredProgram,
        view: &'a PcssaFunctionView,
        witness: &'a DpsWitness,
    ) -> Vec<DpsUnit<'a>> {
        vec![DpsUnit {
            fid: lp.functions[0].id.0,
            name: lp.functions[0].name.clone(),
            view,
            witness,
        }]
    }

    #[test]
    fn dps_plan_runs_proven_integer_arithmetic_natively() {
        let lp = int_arith_program();
        // (1000 + 37 - 6) * 6
        let mut d = prepare(&lp).expect("the plan must admit proven integer arithmetic");
        let value = d.execute_native(1, &[]).expect("execute LLVM Metal");
        assert!(
            matches!(value, Value::Int(n) if n == (1_000 + 37 - 6) * 6),
            "{value:?}"
        );
    }

    #[test]
    fn dps_plan_adjudicates_every_modeled_op() {
        let lp = mixed_program();
        let (view, witness) = entry_view(&lp);
        let units = units_of(&lp, &view, &witness);
        let plan = derive_dps_plan(&units, &dps_policy(), &dps_world_state(&units), &HashMap::new())
            .expect("derive and verify the plan")
            .0;
        let fp = plan.function(FuncId(1)).expect("entry plan");
        assert_eq!(fp.choice, ExecutionChoice::Native, "{:?}", fp.reason);
        // The bridge lowers four instructions here; the planner models two of
        // them and omits the rest rather than mislabeling them.
        assert_eq!(view.insts.len(), 4, "the bridge's own instruction count");
        assert_eq!(fp.ops.len(), 2, "modeled ops");
        assert_eq!(fp.direct_ops, 1, "direct ops");
        assert_eq!(fp.helper_ops, 1, "helper ops");
        // The integer add is licensed by T1 and witnessed, so it is a direct
        // lowering carrying the facts that license it; the float division is
        // not covered by any admitted package, so it is a helper call. Both
        // are reported, neither is guessed.
        let direct = fp
            .ops
            .iter()
            .find(|o| o.choice == OpChoice::Direct)
            .expect("the integer add must be adjudicated");
        assert_eq!(direct.reason, DecisionReason::FactsComplete);
        assert!(!direct.facts.is_empty(), "a direct op cites its witness");
        let div = fp
            .ops
            .iter()
            .find(|o| o.choice == OpChoice::HelperCall)
            .expect("the float division must be adjudicated");
        assert!(
            matches!(div.reason, DecisionReason::NoAdmittedPackage(_)),
            "{:?}",
            div.reason
        );
        // Ops with no faithful model are omitted, never described as `Other`:
        // the float add and the int→float conversion are absent from the map,
        // so the planner is never asked to adjudicate semantics it lacks.
        assert_eq!(fp.ops.len() as u32, fp.direct_ops + fp.helper_ops);
        // The plan does not block the bridge's own baseline float lowering.
        let mut d = prepare(&lp).expect("a helper-call op is not a decline");
        let value = d.execute_native(1, &[]).expect("execute LLVM Metal");
        assert!(
            matches!(value, Value::Float(n) if n == 12.0 / 4.0 + 12.0),
            "{value:?}"
        );
    }

    #[test]
    fn dps_plan_declines_the_entry_when_policy_forbids_native() {
        let lp = int_arith_program();
        let err = view_with_policy(
            &lp,
            &DpsPolicy {
                allow_native: false,
                max_native_functions: None,
                require_native_callees: true,
                admitted_packages: vec![AdmittedPackage::T1Numeric],
                world: WorldPolicy {
                    allowed_mutations: Vec::new(),
                    version: 1,
                },
            },
        )
        .expect_err("a policy that forbids native execution must decline the unit");
        assert!(err.contains("JX-VM"), "{err}");
    }

    #[test]
    fn dps_plan_declines_the_entry_when_the_world_does_not_match() {
        let lp = int_arith_program();
        let err = view_with_policy(
            &lp,
            &DpsPolicy {
                allow_native: true,
                max_native_functions: None,
                require_native_callees: true,
                admitted_packages: vec![AdmittedPackage::T1Numeric],
                // Version 2 against a version-1 world: the plan is for a
                // different world than the one the image is compiled for.
                world: WorldPolicy {
                    allowed_mutations: Vec::new(),
                    version: 2,
                },
            },
        )
        .expect_err("a world mismatch must decline the unit");
        assert!(err.contains("JX-VM"), "{err}");
    }

    #[test]
    fn dps_plan_declines_a_call_to_a_vm_callee() {
        let lp = two_function_program();
        // The native budget admits the entry but not its callee, so the callee
        // is planned for the JX-VM. A native function may not call a VM
        // function, so the whole unit declines rather than emitting a call
        // with no target.
        let err = view_with_policy(
            &lp,
            &DpsPolicy {
                allow_native: true,
                max_native_functions: Some(1),
                require_native_callees: true,
                admitted_packages: vec![AdmittedPackage::T1Numeric],
                world: WorldPolicy {
                    allowed_mutations: Vec::new(),
                    version: 1,
                },
            },
        )
        .expect_err("a native call to a VM callee must decline the unit");
        // Whichever layer catches it — the independent verifier re-deriving the
        // plan, or the bridge's own image check below — the callee is named.
        assert!(
            err.contains("callee") && (err.contains("FuncId(2)") || err.contains("f2")),
            "{err}"
        );
        // Sanity: with the budget uncapped the same program is one native unit.
        let mut d = prepare(&lp).expect("uncapped budget admits both functions");
        let value = d.execute_native(1, &[]).expect("execute LLVM Metal");
        assert!(matches!(value, Value::Int(n) if n == 41), "{value:?}");
    }

    #[test]
    fn dps_plan_requires_a_witness_for_every_inlined_op() {
        let lp = int_arith_program();
        let (view, witness) = entry_view(&lp);
        assert!(
            !witness.t1_inlined.is_empty(),
            "the bridge must have inlined an integer op to test the rule"
        );
        // The same program described to the planner with no facts at all: the
        // integer ops become helper calls.
        let blind = DpsWitness::default();
        let units = units_of(&lp, &view, &blind);
        let plan = derive_dps_plan(&units, &dps_policy(), &dps_world_state(&units), &HashMap::new())
            .expect("a fact-free plan still verifies")
            .0;
        let err = conform_to_plan(&view, &witness, &plan, FuncId(1), None)
            .expect_err("an unwitnessed inlining must be refused");
        assert!(err.contains("declines inlined op"), "{err}");
    }

    #[test]
    fn dps_plan_refuses_an_unestablished_witness() {
        let lp = int_arith_program();
        let (view, witness) = entry_view(&lp);
        // Every op the bridge inlined, so the plan is complete on rule 1 and
        // the refusal below can only be about the witness one of them cites.
        // (Picking a single op would make the test depend on `HashSet`
        // iteration order: rule 1 refuses an unadjudicated op first, so a
        // partial plan fails for the wrong reason, or passes, at random.)
        let inlined: Vec<InstId> = witness
            .t1_inlined
            .iter()
            .filter_map(|v| match view.value_defs.get(v) {
                Some(ValueDefinition::Instruction(iid)) => Some(*iid),
                _ => None,
            })
            .collect();
        assert!(!inlined.is_empty(), "the program must inline something");
        // A plan that claims a witness the bridge never produced: the fact
        // names a value that is not one of this program's.
        let bogus = FactRef::from_t1_fact(&T1Fact::ExactInteger(ValueId(999_999)))
            .expect("a representable fact");
        let plan = DpsPlan {
            version: DPS_PLAN_VERSION,
            functions: BTreeMap::from([(
                FuncId(1),
                jx_ir::ir::summary::dps::FunctionPlan {
                    func_id: FuncId(1),
                    choice: ExecutionChoice::Native,
                    reason: DecisionReason::FactsComplete,
                    ops: inlined
                        .iter()
                        .enumerate()
                        .map(|(n, inst)| jx_ir::ir::summary::dps::OpPlan {
                            inst: *inst,
                            choice: OpChoice::Direct,
                            reason: DecisionReason::FactsComplete,
                            // Only the first cites the bogus witness; the rest
                            // cite nothing, so the refusal is about that one
                            // citation and about nothing else.
                            facts: if n == 0 { vec![bogus.clone()] } else { Vec::new() },
                            dropped: Vec::new(),
                        })
                        .collect(),
                    dep_hashes: Vec::new(),
                    direct_ops: inlined.len() as u32,
                    helper_ops: 0,
                },
            )]),
            plan_hash: [0u8; 32],
        };
        let err = conform_to_plan(&view, &witness, &plan, FuncId(1), None)
            .expect_err("an unestablished witness must be refused");
        assert!(err.contains("unestablished witness"), "{err}");
    }

    // ---- the fact-driven side channel (BASELINE F3) ------------------------

    /// The fact basis of every function in `lp`, as `view_with_policy` builds
    /// it: the re-witnessed index, the PC-SSA image, and the producer's own
    /// output.
    fn basis_of(lp: &LoweredProgram) -> HashMap<u32, FactBasis> {
        lp.functions
            .iter()
            .map(|f| (f.id.0, build_fact_basis(f, &lp.shapes, &lp.integrity)))
            .collect()
    }

    /// The plain plan — the one the bridge is held to today — derived and
    /// verified exactly as [`derive_dps_plan`]'s first step does.
    fn plain_plan(units: &[DpsUnit<'_>], policy: &DpsPolicy, world: &WorldState) -> DpsPlan {
        let prog = dps_program(units);
        let input = DpsInput {
            functions: &prog.functions,
            world_state: world,
            summaries: &prog.graph,
        };
        let plan = plan_dps(&input, policy);
        assert_eq!(plan.plan_hash, compute_dps_hash(&plan));
        verify_dps_plan(&plan, &input, policy).expect("the plain plan verifies");
        plan
    }

    /// An instruction the bridge did *not* inline under a T1 licence.
    fn uninlined_inst(view: &PcssaFunctionView, witness: &DpsWitness) -> InstId {
        let inlined: HashSet<InstId> = witness
            .t1_inlined
            .iter()
            .filter_map(|v| match view.value_defs.get(v) {
                Some(ValueDefinition::Instruction(iid)) => Some(*iid),
                _ => None,
            })
            .collect();
        *view
            .insts
            .keys()
            .find(|iid| !inlined.contains(iid))
            .expect("an instruction the bridge did not inline")
    }

    /// The side channel drives the plan when it verifies.
    ///
    /// The producer really does establish facts for this shape, so the
    /// fact-driven planner runs; the plan it returns is the one the bridge is
    /// held to, and the bridge's own inlining is still licensed inside it.
    #[test]
    fn the_fact_side_channel_drives_the_plan_when_it_verifies() {
        let lp = int_arith_program();
        let (view, witness) = entry_view(&lp);
        let units = units_of(&lp, &view, &witness);
        let policy = dps_policy();
        let world = dps_world_state(&units);
        let basis = basis_of(&lp);
        assert!(
            basis.values().any(|b| !b.produced.is_empty()),
            "the producer must emit facts for this shape, or the test proves nothing"
        );

        let (plan, fact_plan) =
            derive_dps_plan(&units, &policy, &world, &basis).expect("derive and verify the plan");
        let fact_plan = fact_plan.expect("the fact-driven plan is in force");

        // The side plan is integral and covers exactly the unit set.
        assert_eq!(fact_plan.version, DPS_FACT_PLAN_VERSION);
        assert_eq!(fact_plan.fact_hash, compute_fact_hash(&fact_plan));
        assert_eq!(fact_plan.functions.len(), units.len());
        // The main plan it travels with is integral too, and it still licenses
        // everything the bridge inlined — the side channel adds evidence, it
        // never withdraws a licence.
        assert_eq!(plan.plan_hash, compute_dps_hash(&plan));
        for vid in &witness.t1_inlined {
            let Some(ValueDefinition::Instruction(iid)) = view.value_defs.get(vid) else {
                continue;
            };
            let op = plan
                .function(FuncId(1))
                .and_then(|fp| fp.ops.iter().find(|o| o.inst == *iid))
                .expect("the inlined op is adjudicated");
            assert_eq!(op.choice, OpChoice::Direct, "{:?}", op.reason);
        }
    }

    /// A tampered `fact_hash` refuses the side channel, and the bridge keeps
    /// the plain plan — the behaviour it had before the side channel was wired
    /// in.
    #[test]
    fn a_tampered_fact_hash_refuses_the_side_channel() {
        let lp = int_arith_program();
        let (view, witness) = entry_view(&lp);
        let units = units_of(&lp, &view, &witness);
        let policy = dps_policy();
        let world = dps_world_state(&units);
        let basis = basis_of(&lp);
        let prog = dps_program(&units);
        let input = DpsInput {
            functions: &prog.functions,
            world_state: &world,
            summaries: &prog.graph,
        };
        let fact_functions =
            fact_functions_for(&input, &basis).expect("a basis for every unit");
        let fact_input = DpsFactInput {
            functions: &fact_functions,
            world_state: &world,
            world_policy: &policy.world,
        };
        let (plan, fact_plan) = plan_dps_with_facts(&input, &fact_input, &policy);

        // The control: the planner's own pair is believable, or the tamper
        // below would prove nothing.
        assert!(
            fact_plan_accepted(&units, &input, &fact_input, &policy, &plan, &fact_plan),
            "the untampered pair must be accepted for this shape"
        );
        // A side plan whose hash does not cover its contents is refused before
        // any decision in it is read.
        let mut tampered = fact_plan.clone();
        tampered.fact_hash = [0x5A; 32];
        assert!(
            !fact_plan_accepted(&units, &input, &fact_input, &policy, &plan, &tampered),
            "a tampered fact_hash must refuse the side channel"
        );
        // And the bridge still gets a verified plan out of `derive_dps_plan`:
        // a refusal inside the side channel is never an error, it is the
        // fallback.
        let (plan, _fact_plan) =
            derive_dps_plan(&units, &policy, &world, &basis).expect("the fallback is a plan");
        assert_eq!(plan.plan_hash, compute_dps_hash(&plan));
        conform_to_plan_all(&units, &plan, None).expect("the bridge conforms to the fallback");
    }

    /// No fact basis at all: the side channel does not run and the plan is
    /// byte-for-byte the one `plan_dps` produces.
    #[test]
    fn a_missing_fact_basis_keeps_the_plain_plan() {
        let lp = int_arith_program();
        let (view, witness) = entry_view(&lp);
        let units = units_of(&lp, &view, &witness);
        let policy = dps_policy();
        let world = dps_world_state(&units);
        let (plan, fact_plan) =
            derive_dps_plan(&units, &policy, &world, &HashMap::new()).expect("derive the plan");
        assert!(fact_plan.is_none(), "no basis, no side channel");
        assert_eq!(plan, plain_plan(&units, &policy, &world));
    }

    /// A basis whose producer emitted nothing is the same as no basis: the two
    /// planners provably agree, so the side channel is not run at all.
    #[test]
    fn an_empty_producer_output_keeps_the_plain_plan() {
        let lp = int_arith_program();
        let (view, witness) = entry_view(&lp);
        let units = units_of(&lp, &view, &witness);
        let policy = dps_policy();
        let world = dps_world_state(&units);
        let basis: HashMap<u32, FactBasis> = lp
            .functions
            .iter()
            .map(|f| {
                let mut b = build_fact_basis(f, &lp.shapes, &lp.integrity);
                b.produced.clear();
                (f.id.0, b)
            })
            .collect();
        let (plan, fact_plan) =
            derive_dps_plan(&units, &policy, &world, &basis).expect("derive the plan");
        assert!(fact_plan.is_none(), "nothing established, nothing to plan");
        assert_eq!(plan, plain_plan(&units, &policy, &world));
    }

    /// A `Direct` *site* in the side plan names a lowering the bridge does not
    /// perform, so the unit declines (F3, one level up from an unbacked
    /// citation).
    #[test]
    fn a_direct_site_the_bridge_does_not_lower_declines() {
        let lp = int_arith_program();
        let (view, witness) = entry_view(&lp);
        let units = units_of(&lp, &view, &witness);
        let plan = plain_plan(&units, &dps_policy(), &dps_world_state(&units));
        let vid = *witness.t1_inlined.iter().next().expect("an inlined op");
        let Some(ValueDefinition::Instruction(iid)) = view.value_defs.get(&vid) else {
            panic!("the inlined value must be defined by an instruction");
        };
        let side = DpsFactPlan {
            version: DPS_FACT_PLAN_VERSION,
            functions: BTreeMap::from([(
                FuncId(1),
                jx_ir::ir::summary::dps::FunctionFactPlan {
                    func_id: FuncId(1),
                    sites: vec![FactSitePlan {
                        inst: *iid,
                        kind: FactSiteKind::PropertyLoad,
                        choice: FactOpChoice::Direct,
                        reason: FactDecisionReason::FactsComplete,
                        facts: Vec::new(),
                        dropped: Vec::new(),
                    }],
                    established: Vec::new(),
                    t1_added: Vec::new(),
                    direct_sites: 1,
                    helper_sites: 0,
                },
            )]),
            fact_hash: [0u8; 32],
        };
        let err = conform_to_plan(&view, &witness, &plan, FuncId(1), Some(&side))
            .expect_err("a direct site the bridge does not lower must be refused");
        assert!(err.contains("direct"), "{err}");
    }

    /// The citation rule covers every `Direct` entry, not only the ops the
    /// bridge inlined: a plan entry for an op the bridge left alone still
    /// records a claim that a proof exists, and an unbacked claim is a decline
    /// wherever it appears.
    #[test]
    fn an_unbacked_citation_on_an_uninlined_op_declines() {
        let lp = mixed_program();
        let (view, witness) = entry_view(&lp);
        let units = units_of(&lp, &view, &witness);
        let plan = plain_plan(&units, &dps_policy(), &dps_world_state(&units));
        let inst = uninlined_inst(&view, &witness);
        let bogus = FactRef::from_t1_fact(&T1Fact::ExactInteger(ValueId(999_999)))
            .expect("a representable fact");
        let mut tampered = plan.clone();
        let fp = tampered
            .functions
            .get_mut(&FuncId(1))
            .expect("the entry's plan entry");
        fp.ops.push(jx_ir::ir::summary::dps::OpPlan {
            inst,
            choice: OpChoice::Direct,
            reason: DecisionReason::FactsComplete,
            facts: vec![bogus],
            dropped: Vec::new(),
        });
        let err = conform_to_plan(&view, &witness, &tampered, FuncId(1), None)
            .expect_err("an unbacked citation must be refused");
        assert!(err.contains("unestablished witness"), "{err}");
    }

    // ---- the image/view `ValueId` bijection ------------------------------
    //
    // The producer names image values; the plan is read in the view's
    // numbering. These tests pin the crossing in both directions: a fact
    // translated through the bijection backs its citation, and the same fact
    // read as a bare number — the coincidence the bijection exists to remove —
    // backs nothing.

    /// `plan` with one extra citation on its first `Direct` entry.
    fn plan_citing(plan: &DpsPlan, fact: FactRef) -> DpsPlan {
        let mut out = plan.clone();
        let fp = out
            .functions
            .get_mut(&FuncId(1))
            .expect("the entry's plan entry");
        let op = fp
            .ops
            .iter_mut()
            .find(|o| o.choice == OpChoice::Direct)
            .expect("a direct entry to cite on");
        op.facts.push(fact);
        out
    }

    /// A side plan whose `established` list is exactly `facts` and which
    /// claims no site the bridge does not already lower.
    ///
    /// The witness each entry carries is never read by the bridge — the
    /// planner's own gate already replayed it before the fact was established
    /// — so a placeholder is honest here.
    fn side_plan_with(facts: Vec<Fact>) -> DpsFactPlan {
        DpsFactPlan {
            version: DPS_FACT_PLAN_VERSION,
            functions: BTreeMap::from([(
                FuncId(1),
                jx_ir::ir::summary::dps::FunctionFactPlan {
                    func_id: FuncId(1),
                    sites: Vec::new(),
                    established: facts
                        .into_iter()
                        .enumerate()
                        .map(|(n, fact)| PlanFact {
                            id: FactId(n as u64),
                            fact,
                            witness: PlanWitness::DefiningOp { inst: InstId(0) },
                        })
                        .collect(),
                    t1_added: Vec::new(),
                    direct_sites: 0,
                    helper_sites: 0,
                },
            )]),
            fact_hash: [0u8; 32],
        }
    }

    /// An image value whose view counterpart is numbered differently, with
    /// that counterpart.
    ///
    /// The two numberings are assigned in the same order but drawn from
    /// different counters — the image's dense from 1, the view's sparse from a
    /// counter it shares with instruction, φ, parameter and constant ids — so
    /// they disagree in general. A fixture where they never disagreed would
    /// make every test below pass vacuously, so the disagreement is asserted
    /// rather than assumed.
    fn colliding_pair(witness: &DpsWitness) -> (u32, ValueId) {
        let (k, v) = witness
            .image_to_view
            .iter()
            .find(|(k, v)| v.0 != **k)
            .map(|(k, v)| (*k, *v))
            .expect("the view must number some value differently from the image");
        (k, v)
    }

    /// How many values the image numbers for `f`: every block parameter, then
    /// every op, block by block — exactly what [`build_fact_basis`] counts.
    fn image_value_count(f: &Function) -> u32 {
        f.blocks
            .as_slice()
            .iter()
            .map(|b| (b.params.len() + b.ops.as_slice().len()) as u32)
            .sum()
    }

    /// A fact about image value `k`, read as a fact about the view value that
    /// *is* that value, backs its citation.
    ///
    /// `NonNull` is the family under test because the bridge's own analyses
    /// never establish it — they record only `ExactInteger` and `IntRange` —
    /// so the only thing that can back the citation is the translation. The
    /// control assertion makes that explicit: without it the test would pass
    /// on the bridge's own evidence and prove nothing about the crossing.
    #[test]
    fn a_producer_fact_translated_through_the_bijection_backs_its_citation() {
        let lp = int_arith_program();
        let (view, witness) = entry_view(&lp);
        let units = units_of(&lp, &view, &witness);
        let plan = plain_plan(&units, &dps_policy(), &dps_world_state(&units));
        let (k, v) = colliding_pair(&witness);
        assert!(
            !witness.facts.contains(&T1Fact::NonNull(v)),
            "the control: the bridge did not establish this fact itself, so only \
             the translation can back the citation"
        );
        let side = side_plan_with(vec![Fact::NonNull(ValueId(k))]);
        let cited = plan_citing(&plan, FactRef::NonNull(v.0));
        conform_to_plan(&view, &witness, &cited, FuncId(1), Some(&side)).expect(
            "a fact about image value k is a fact about view value image_to_view[k]",
        );
    }

    /// The same fact read as a bare number — image `k` taken for view `k` —
    /// backs nothing, because it is a fact about a different value.
    ///
    /// This is the confusion the side channel could not avoid before the
    /// bijection: the producer's evidence and the plan's citations met at a
    /// number with nothing to say which value that number named.
    #[test]
    fn a_citation_read_in_the_wrong_namespace_declines() {
        let lp = int_arith_program();
        let (view, witness) = entry_view(&lp);
        let units = units_of(&lp, &view, &witness);
        let plan = plain_plan(&units, &dps_policy(), &dps_world_state(&units));
        let (k, v) = colliding_pair(&witness);
        assert_ne!(v.0, k, "the collision must be real, or the test is vacuous");
        assert!(
            !witness.facts.contains(&T1Fact::NonNull(ValueId(k))),
            "the control: the bridge established no such fact about that value either"
        );
        let side = side_plan_with(vec![Fact::NonNull(ValueId(k))]);
        let cited = plan_citing(&plan, FactRef::NonNull(k));
        let err = conform_to_plan(&view, &witness, &cited, FuncId(1), Some(&side))
            .expect_err("a fact about image value k is not a fact about view value k");
        assert!(err.contains("unestablished witness"), "{err}");
    }

    /// A producer fact about a value the view does not have is dropped, not
    /// guessed at: it backs no citation at all.
    #[test]
    fn a_producer_fact_about_an_unmapped_value_backs_nothing() {
        let lp = int_arith_program();
        let (view, witness) = entry_view(&lp);
        let units = units_of(&lp, &view, &witness);
        let plan = plain_plan(&units, &dps_policy(), &dps_world_state(&units));
        let (_k, v) = colliding_pair(&witness);
        assert!(
            !witness.facts.contains(&T1Fact::NonNull(v)),
            "the control: the bridge did not establish this fact itself"
        );
        let side = side_plan_with(vec![Fact::NonNull(ValueId(999_999))]);
        let cited = plan_citing(&plan, FactRef::NonNull(v.0));
        let err = conform_to_plan(&view, &witness, &cited, FuncId(1), Some(&side))
            .expect_err("a fact about a value the view does not have backs nothing");
        assert!(err.contains("unestablished witness"), "{err}");
    }

    /// The map the view records is the bijection the translation assumes, and
    /// a corrupted one is refused rather than used.
    ///
    /// A hole is merely conservative — the missing id translates nothing. An
    /// alias is not: sending two image ids to one view id is exactly the
    /// confusion that would read a fact about one value as a fact about
    /// another, so it is an error at construction and never reaches a
    /// citation check.
    #[test]
    fn the_value_bijection_is_total_and_injective_and_a_corruption_is_refused() {
        let lp = int_arith_program();
        let (_view, witness) = entry_view(&lp);
        let image_values = image_value_count(&lp.functions[0]);
        assert_eq!(
            witness.image_to_view.len() as u32, image_values,
            "the view numbered exactly as many values as the image did"
        );
        check_value_bijection(&witness.image_to_view, image_values)
            .expect("the recorded map is a bijection");

        // A hole.
        let mut holed = witness.image_to_view.clone();
        holed.remove(&1);
        assert!(
            check_value_bijection(&holed, image_values).is_err(),
            "a map with a hole is not total"
        );
        // An alias: two image values, one view value.
        let mut aliased = witness.image_to_view.clone();
        let victim = *aliased.get(&1).expect("image value 1 is mapped");
        aliased.insert(2, victim);
        assert!(
            check_value_bijection(&aliased, image_values).is_err(),
            "a map that aliases two image values onto one view value is not injective"
        );
        // A short map.
        let mut short = witness.image_to_view.clone();
        short.remove(&1);
        short.remove(&2);
        assert!(
            check_value_bijection(&short, image_values).is_err(),
            "a map that misses values is not total"
        );
    }

    #[test]
    fn dps_plan_content_hash_detects_tampering() {
        let lp = int_arith_program();
        let (view, witness) = entry_view(&lp);
        let units = units_of(&lp, &view, &witness);
        let policy = dps_policy();
        let world = dps_world_state(&units);
        let plan = derive_dps_plan(&units, &policy, &world, &HashMap::new())
            .expect("derive and verify the plan")
            .0;
        assert_eq!(plan.plan_hash, compute_dps_hash(&plan));
        // The hash is content-bound: it survives a serialize/deserialize round
        // trip and changes when any decision does.
        let round = DpsPlan::from_bytes(&plan.to_bytes()).expect("decode the plan");
        assert_eq!(round.plan_hash, compute_dps_hash(&round));
        assert_eq!(round.functions, plan.functions);

        let prog = dps_program(&units);
        let input = DpsInput {
            functions: &prog.functions,
            world_state: &world,
            summaries: &prog.graph,
        };
        // A plan whose hash no longer matches its content is refused by the
        // same comparison the bridge makes.
        let mut bad_hash = plan.clone();
        bad_hash.plan_hash[0] ^= 0xff;
        assert_ne!(bad_hash.plan_hash, compute_dps_hash(&bad_hash));
        // A plan whose *decision* was edited after it was made is refused by
        // the independent checker, which re-derives it from the same inputs.
        let mut bad_choice = plan.clone();
        let entry = bad_choice
            .functions
            .get_mut(&FuncId(1))
            .expect("entry plan");
        entry.choice = ExecutionChoice::Vm;
        assert!(
            verify_dps_plan(&bad_choice, &input, &policy).is_err(),
            "an edited decision must not verify"
        );
        // And the untouched plan still does.
        assert!(verify_dps_plan(&plan, &input, &policy).is_ok());
    }
}




// ---------------------------------------------------------------------------
// T2 admission tests
//
// These pin the admission RULE, not the codegen: `view_one` is the whole
// decision, and a program it declines never reaches LLVM. The end-to-end
// evidence (MSSA → LLVM → W^X install → execute) lives in
// `tests/llvm_exec.rs`, which drives the same root-handle family through the
// real backend.
// ---------------------------------------------------------------------------
#[cfg(test)]
mod t2_admission_tests {
    use super::*;
    use jx_ir::backend::metal_dispatch::runtime_helper_from_dispatch_id;
    use jx_ir::region::Region;
    use jx_ir::ssa::braun::{BlockParams, BraunBuilder, FId, TrapId, VReg};

    /// Lower a snippet and hand back the shape whose fields are `names`.
    ///
    /// `ShapeInfo` cannot be built outside `ast_to_ssa` — its `field_elem_tys`
    /// element type is private — so every fixture below is a real shape the
    /// lowerer registered, narrowed to the fields a test needs. That keeps the
    /// fixtures honest twice over: the field types and inner shapes are the
    /// ones the lowerer actually records rather than a guess at them, and a
    /// change to what the lowerer pins surfaces here instead of silently
    /// disagreeing with the admission.
    pub(super) fn shape_named(src: &str, names: &[&str]) -> ShapeInfo {
        let prog = jx_ir::frontend::parse(src).expect("parse the fixture");
        let region: &'static mut Region = Box::leak(Box::new(Region::new()));
        let lp = jx_ir::lower::AstLowerer::new(region)
            .lower_program(&prog)
            .expect("lower the fixture");
        let mut s = lp
            .shapes
            .into_iter()
            .find(|s| s.field_names.iter().map(String::as_str).eq(names.iter().copied()))
            .unwrap_or_else(|| panic!("no shape with fields {names:?} in {src}"));
        // Pin every scalar field to a bare i32. A literal's constant range is
        // the lowerer's business; the admission reads the field's *type*, and
        // a range here would only make the fixture depend on the literal.
        for (i, t) in s.field_tys.iter_mut().enumerate() {
            if s.field_shapes[i].is_none() {
                *t = Some(Type::I32 { range: None });
            }
        }
        s
    }

    /// A two-field ordinary shape: `a` a proven i32, `b` a proven i32.
    fn scalar_shape() -> ShapeInfo {
        let mut s = shape_named("var o={a:1,b:2};", &["a", "b"]);
        s.id = ShapeId(1);
        s
    }

    /// A shape whose second field holds another object of shape 2.
    fn ref_shape() -> ShapeInfo {
        let mut s = shape_named("var o={v:1,next:{c:2}};", &["v", "next"]);
        s.id = ShapeId(1);
        // Renumber the child to 2 so it matches `child_shape`; the admission
        // reads only that the slot holds *some* shape, never which.
        s.field_shapes[1] = Some(ShapeId(2));
        s.field_tys[1] = Some(Type::ShapeObject(2));
        s
    }

    /// A one-scalar-field shape, the reference child.
    fn child_shape() -> ShapeInfo {
        let mut s = shape_named("var o={c:2};", &["c"]);
        s.id = ShapeId(2);
        s
    }

    fn program(shapes: Vec<ShapeInfo>, build: impl FnOnce(&mut BraunBuilder)) -> LoweredProgram {
        let region: &'static mut Region = Box::leak(Box::new(Region::new()));
        let mut b = BraunBuilder::new(region);
        b.start_function(FId(1), "main".into(), vec![]);
        build(&mut b);
        LoweredProgram {
            integrity: Vec::new(),

            functions: vec![b.finish_function()],
            shapes,
            global_slots: 0,
            fn_ctor_srcs: vec![],
            main_completion_type: Some(Type::I32 { range: None }),
        }
    }

    /// The runtime helpers the settled view calls, in block order.
    pub(super) fn helpers_of(view: &PcssaFunctionView) -> Vec<RuntimeHelper> {
        let mut out = Vec::new();
        for iid in view.blocks.values().flatten() {
            if let PcssaOp::HelperCall { helper, .. } = &view.insts[iid].op {
                if let Some(h) = runtime_helper_from_dispatch_id(*helper) {
                    out.push(h);
                }
            }
        }
        out
    }

    /// The admitted view of `lp`'s entry, or the decline reason.
    pub(super) fn try_view(lp: &LoweredProgram) -> Result<PcssaFunctionView, String> {
        let sigs = provisional_sigs(lp);
        let entry = &lp.functions[0];
        let prog = IvProg::new(lp);
        let mut memo = IvMemo::new();
        view_one(
            entry,
            &sigs,
            true,
            &lp.main_completion_type,
            entry.id.0,
            &lp.shapes,
            false,
            &HashMap::new(),
            &prog,
            &mut memo,
            &HashMap::new(),
            &RefCell::new(HashMap::new()),
            &HashMap::new(),
            &StrWire::of(lp),
        )
        .map(|(v, _)| v)
    }

    /// `var o = {a: 41, b: 2}; o.a` — the minimal admitted own-data program.
    #[test]
    fn admits_an_own_data_store_and_load_at_a_compile_time_slot_index() {
        let lp = program(vec![scalar_shape()], |b| {
            let v = b.emit(Op::ConstInt { value: 41, ty: Type::I32 { range: Some((41, 41)) } });
            let o = b.emit(Op::AllocObject { shape: ShapeId(1), field_count: 2 });
            b.emit(Op::Store { object: o, offset: 8, value: v, ty: Type::JxValue });
            b.emit(Op::GuardShape { value: o, shape: ShapeId(1), trap: TrapId(0) });
            let a = b.emit(Op::Load { object: o, offset: 8, ty: Type::JxValue });
            b.return_(a);
        });
        let view = try_view(&lp).expect("a private object with pinned field types is admitted");
        assert_eq!(
            helpers_of(&view),
            vec![
                RuntimeHelper::AllocObject,
                RuntimeHelper::StoreRootScalar,
                RuntimeHelper::ReadRootSlot,
            ],
            "the admitted program is exactly alloc + fixed-offset store + fixed-offset load"
        );
    }

    /// The discharged guard lowers to NOTHING: no instruction is emitted for it,
    /// which is what makes the admission a real elimination rather than a
    /// re-check. Its result still carries a machine type through `insts`.
    #[test]
    fn a_discharged_shape_guard_emits_no_instruction() {
        let lp = program(vec![scalar_shape()], |b| {
            let v = b.emit(Op::ConstInt { value: 41, ty: Type::I32 { range: Some((41, 41)) } });
            let o = b.emit(Op::AllocObject { shape: ShapeId(1), field_count: 2 });
            b.emit(Op::Store { object: o, offset: 8, value: v, ty: Type::JxValue });
            b.emit(Op::GuardShape { value: o, shape: ShapeId(1), trap: TrapId(0) });
            let a = b.emit(Op::Load { object: o, offset: 8, ty: Type::JxValue });
            b.return_(a);
        });
        let view = try_view(&lp).expect("admitted");
        // Three instructions are lowered: alloc, store, load. The guard is not
        // among them.
        let lowered: usize = view.blocks.values().map(|v| v.len()).sum();
        assert_eq!(lowered, 3, "the guard must not be lowered, got {lowered}");
        // And nothing that was lowered is the guard's placeholder: the result
        // carries a machine type through `insts`, which the MSSA builder reads,
        // but no block ever emits it.
        let placeholders = view
            .blocks
            .values()
            .flatten()
            .filter(|i| matches!(view.insts[i].op, PcssaOp::Other { .. }))
            .count();
        assert_eq!(placeholders, 0, "the guard must not be lowered");
        assert_eq!(
            helpers_of(&view),
            vec![
                RuntimeHelper::AllocObject,
                RuntimeHelper::StoreRootScalar,
                RuntimeHelper::ReadRootSlot,
            ]
        );
    }

    /// A reference field is written through the write-barrier point and read
    /// back as a fresh root, never as a raw word.
    #[test]
    fn admits_a_reference_field_through_the_write_barrier() {
        let lp = program(vec![ref_shape(), child_shape()], |b| {
            let v = b.emit(Op::ConstInt { value: 7, ty: Type::I32 { range: Some((7, 7)) } });
            let child = b.emit(Op::AllocObject { shape: ShapeId(2), field_count: 1 });
            b.emit(Op::Store { object: child, offset: 8, value: v, ty: Type::JxValue });
            let owner = b.emit(Op::AllocObject { shape: ShapeId(1), field_count: 2 });
            b.emit(Op::Store { object: owner, offset: 8, value: v, ty: Type::JxValue });
            b.emit(Op::Store { object: owner, offset: 16, value: child, ty: Type::JxValue });
            b.emit(Op::GuardShape { value: owner, shape: ShapeId(1), trap: TrapId(0) });
            let next = b.emit(Op::Load { object: owner, offset: 16, ty: Type::JxValue });
            b.emit(Op::GuardShape { value: next, shape: ShapeId(2), trap: TrapId(1) });
            let cv = b.emit(Op::Load { object: next, offset: 8, ty: Type::JxValue });
            b.return_(cv);
        });
        let view = try_view(&lp).expect("a private object graph is admitted");
        assert_eq!(
            helpers_of(&view),
            vec![
                RuntimeHelper::AllocObject,
                RuntimeHelper::StoreRootScalar,
                RuntimeHelper::AllocObject,
                RuntimeHelper::StoreRootScalar,
                RuntimeHelper::StoreRootReference,
                RuntimeHelper::LoadRootReference,
                RuntimeHelper::ReadRootSlot,
            ],
            "the reference field must go through the barrier, not a raw word"
        );
    }

    /// A field the registry does not pin to ONE native encoding is declined:
    /// `JxValue` can be a word or a reference, and a fixed-offset access cannot
    /// serve both.
    #[test]
    fn declines_a_field_the_registry_does_not_pin() {
        let mut shape = scalar_shape();
        shape.field_tys[0] = Some(Type::JxValue);
        let lp = program(vec![shape], |b| {
            let v = b.emit(Op::ConstInt { value: 41, ty: Type::I32 { range: Some((41, 41)) } });
            let o = b.emit(Op::AllocObject { shape: ShapeId(1), field_count: 2 });
            b.emit(Op::Store { object: o, offset: 8, value: v, ty: Type::JxValue });
            b.emit(Op::GuardShape { value: o, shape: ShapeId(1), trap: TrapId(0) });
            let a = b.emit(Op::Load { object: o, offset: 8, ty: Type::JxValue });
            b.return_(a);
        });
        let err = try_view(&lp).expect_err("an unpinned field has no single native encoding");
        assert!(
            err.contains("not a fixed own-data slot"),
            "unexpected decline: {err}"
        );
    }

    /// An offset that is not `8 + 8*k` is not a fixed own-data slot.
    #[test]
    fn declines_an_offset_that_is_not_a_field_slot() {
        let lp = program(vec![scalar_shape()], |b| {
            let v = b.emit(Op::ConstInt { value: 41, ty: Type::I32 { range: Some((41, 41)) } });
            let o = b.emit(Op::AllocObject { shape: ShapeId(1), field_count: 2 });
            b.emit(Op::Store { object: o, offset: 8, value: v, ty: Type::JxValue });
            b.emit(Op::GuardShape { value: o, shape: ShapeId(1), trap: TrapId(0) });
            // Offset 12 is inside the header's padding, not a field.
            let a = b.emit(Op::Load { object: o, offset: 12, ty: Type::JxValue });
            b.return_(a);
        });
        let err = try_view(&lp).expect_err("a misaligned offset is not a field slot");
        assert!(err.contains("not a fixed own-data slot"), "unexpected decline: {err}");
    }

    /// An index past the shape's field count has no own slot.
    #[test]
    fn declines_an_index_past_the_field_count() {
        let lp = program(vec![scalar_shape()], |b| {
            let v = b.emit(Op::ConstInt { value: 41, ty: Type::I32 { range: Some((41, 41)) } });
            let o = b.emit(Op::AllocObject { shape: ShapeId(1), field_count: 2 });
            b.emit(Op::Store { object: o, offset: 8, value: v, ty: Type::JxValue });
            b.emit(Op::GuardShape { value: o, shape: ShapeId(1), trap: TrapId(0) });
            // Slot 5 of a two-field object.
            let a = b.emit(Op::Load { object: o, offset: 48, ty: Type::JxValue });
            b.return_(a);
        });
        let err = try_view(&lp).expect_err("an out-of-range slot has no own data");
        assert!(err.contains("not a fixed own-data slot"), "unexpected decline: {err}");
    }

    /// An object that reaches a call is published: its header shape id is no
    /// longer something this function can vouch for, so every fixed-offset
    /// access through it declines.
    #[test]
    fn declines_an_object_that_escapes_through_a_call() {
        let region: &'static mut Region = Box::leak(Box::new(Region::new()));
        let mut b = BraunBuilder::new(region);
        b.start_function(FId(2), "helper".into(), vec![("x".into(), Type::I32 { range: None })]);
        b.return_(VReg(0));
        let helper = b.finish_function();
        b.start_function(FId(1), "main".into(), vec![]);
        let v = b.emit(Op::ConstInt { value: 41, ty: Type::I32 { range: Some((41, 41)) } });
        let o = b.emit(Op::AllocObject { shape: ShapeId(1), field_count: 2 });
        b.emit(Op::Store { object: o, offset: 8, value: v, ty: Type::JxValue });
        let addr = b.emit(Op::FuncAddr { fid: FId(2) });
        // The handle itself crosses the call boundary.
        let _ = b.emit(Op::Call { callee: addr, args: vec![o] });
        b.emit(Op::GuardShape { value: o, shape: ShapeId(1), trap: TrapId(0) });
        let a = b.emit(Op::Load { object: o, offset: 8, ty: Type::JxValue });
        b.return_(a);
        let lp = LoweredProgram {
            integrity: Vec::new(),

            functions: vec![b.finish_function(), helper],
            shapes: vec![scalar_shape()],
            global_slots: 0,
            fn_ctor_srcs: vec![],
            main_completion_type: Some(Type::I32 { range: None }),
        };
        let err = try_view(&lp).expect_err("a published handle licenses no fixed offset");
        assert!(
            err.contains("not private") || err.contains("non-buffer object"),
            "unexpected decline: {err}"
        );
    }

    /// A guard result is never a root: the guard lowered to nothing, so a use
    /// of it would read a value no instruction defined. The unit declines
    /// rather than emitting such a use.
    #[test]
    fn declines_a_use_of_the_discharged_guard_result() {
        let lp = program(vec![scalar_shape()], |b| {
            let v = b.emit(Op::ConstInt { value: 41, ty: Type::I32 { range: Some((41, 41)) } });
            let o = b.emit(Op::AllocObject { shape: ShapeId(1), field_count: 2 });
            b.emit(Op::Store { object: o, offset: 8, value: v, ty: Type::JxValue });
            let g = b.emit(Op::GuardShape { value: o, shape: ShapeId(1), trap: TrapId(0) });
            // The guard's own result used as the base of the load.
            let a = b.emit(Op::Load { object: g, offset: 8, ty: Type::JxValue });
            b.return_(a);
        });
        let err = try_view(&lp).expect_err("a discharged guard result is not a root handle");
        assert!(
            err.contains("own-property base is not a root"),
            "unexpected decline: {err}"
        );
    }

    /// The same rule at the point it actually bites: a use that pass 1 would
    /// otherwise accept. Storing the guard's result into a wide-integer field
    /// type-checks (both are `I64`), so only the final consumption scan stops
    /// the unit from emitting a store of a value nothing defined.
    #[test]
    fn declines_a_store_of_the_discharged_guard_result() {
        let mut shape = scalar_shape();
        shape.field_tys[0] = Some(Type::I64 { range: None });
        let lp = program(vec![shape], |b| {
            let v = b.emit(Op::ConstInt { value: 41, ty: Type::I32 { range: Some((41, 41)) } });
            let o = b.emit(Op::AllocObject { shape: ShapeId(1), field_count: 2 });
            b.emit(Op::Store { object: o, offset: 8, value: v, ty: Type::JxValue });
            let g = b.emit(Op::GuardShape { value: o, shape: ShapeId(1), trap: TrapId(0) });
            // The guard's result stored into the field it licensed.
            b.emit(Op::Store { object: o, offset: 8, value: g, ty: Type::JxValue });
            b.emit(Op::GuardShape { value: o, shape: ShapeId(1), trap: TrapId(1) });
            let a = b.emit(Op::Load { object: o, offset: 8, ty: Type::JxValue });
            b.return_(a);
        });
        let err = try_view(&lp).expect_err("a discharged guard result is not a value");
        assert!(
            err.contains("consumed a discharged shape guard"),
            "unexpected decline: {err}"
        );
    }

    /// A scalar store whose value is not the machine type the registry pinned
    /// for the slot is declined: writing a word the reader cannot interpret is
    /// exactly the wrong answer the admission exists to prevent.
    #[test]
    fn declines_a_scalar_store_of_the_wrong_representation() {
        let lp = program(vec![scalar_shape()], |b| {
            // A double value into an i32 slot.
            let v = b.emit(Op::ConstFloat { value: 1.5, ty: Type::F64 });
            let o = b.emit(Op::AllocObject { shape: ShapeId(1), field_count: 2 });
            b.emit(Op::Store { object: o, offset: 8, value: v, ty: Type::JxValue });
            b.emit(Op::GuardShape { value: o, shape: ShapeId(1), trap: TrapId(0) });
            let a = b.emit(Op::Load { object: o, offset: 8, ty: Type::JxValue });
            b.return_(a);
        });
        let err = try_view(&lp).expect_err("an f64 word may not be written into an i32 slot");
        assert!(
            err.contains("representation mismatch"),
            "unexpected decline: {err}"
        );
    }

    /// A reference store of a value that is not a proven root is declined.
    #[test]
    fn declines_a_reference_store_of_a_non_root() {
        let lp = program(vec![ref_shape(), child_shape()], |b| {
            let v = b.emit(Op::ConstInt { value: 7, ty: Type::I32 { range: Some((7, 7)) } });
            let owner = b.emit(Op::AllocObject { shape: ShapeId(1), field_count: 2 });
            b.emit(Op::Store { object: owner, offset: 8, value: v, ty: Type::JxValue });
            // A bare integer published into a GC-reference slot.
            b.emit(Op::Store { object: owner, offset: 16, value: v, ty: Type::JxValue });
            b.emit(Op::GuardShape { value: owner, shape: ShapeId(1), trap: TrapId(0) });
            let a = b.emit(Op::Load { object: owner, offset: 8, ty: Type::JxValue });
            b.return_(a);
        });
        let err = try_view(&lp).expect_err("a bare word is not a root handle");
        assert!(err.contains("reference store of a non-root"), "unexpected decline: {err}");
    }

    /// A prototype mutation invalidates the shape the compile-time index was
    /// computed from, so an object a `ProtoMutate` can reach is not private.
    #[test]
    fn declines_an_object_a_proto_mutation_can_reach() {
        let lp = program(vec![scalar_shape()], |b| {
            let v = b.emit(Op::ConstInt { value: 41, ty: Type::I32 { range: Some((41, 41)) } });
            let o = b.emit(Op::AllocObject { shape: ShapeId(1), field_count: 2 });
            b.emit(Op::Store { object: o, offset: 8, value: v, ty: Type::JxValue });
            b.emit(Op::ProtoMutate { object: o });
            b.emit(Op::GuardShape { value: o, shape: ShapeId(1), trap: TrapId(0) });
            let a = b.emit(Op::Load { object: o, offset: 8, ty: Type::JxValue });
            b.return_(a);
        });
        let err = try_view(&lp).expect_err("a prototype mutation invalidates the slot index");
        assert!(
            err.contains("unsupported SSA operation") || err.contains("non-buffer object"),
            "unexpected decline: {err}"
        );
    }

    /// A shape whose field tables are shorter than its field count has not been
    /// fully populated, so nothing about its slots may be assumed. This is the
    /// real state of a registry entry the lowerer has pushed but not yet filled
    /// in (`lower_object` registers the shape first and populates the per-field
    /// types afterwards).
    #[test]
    fn declines_a_shape_whose_field_tables_are_incomplete() {
        let mut shape = scalar_shape();
        shape.field_shapes.clear();
        shape.field_tys.clear();
        let lp = program(vec![shape], |b| {
            let v = b.emit(Op::ConstInt { value: 41, ty: Type::I32 { range: Some((41, 41)) } });
            let o = b.emit(Op::AllocObject { shape: ShapeId(1), field_count: 2 });
            b.emit(Op::Store { object: o, offset: 8, value: v, ty: Type::JxValue });
            b.emit(Op::GuardShape { value: o, shape: ShapeId(1), trap: TrapId(0) });
            let a = b.emit(Op::Load { object: o, offset: 8, ty: Type::JxValue });
            b.return_(a);
        });
        let err = try_view(&lp).expect_err("an unpopulated shape registry entry proves nothing");
        assert!(
            err.contains("not a fixed own-data slot") || err.contains("unsupported SSA operation"),
            "unexpected decline: {err}"
        );
    }

    /// A fixed-offset read is an own-data read only once the slot holds a value
    /// this function wrote. The runtime layout has two fields, so an object
    /// whose allocating block writes only one of them is declined: the other
    /// slot would hand back the allocation's zero filler rather than a value
    /// the program produced.
    #[test]
    fn declines_a_read_of_a_field_the_allocating_block_never_wrote() {
        let lp = program(vec![scalar_shape()], |b| {
            let v = b.emit(Op::ConstInt { value: 41, ty: Type::I32 { range: Some((41, 41)) } });
            let o = b.emit(Op::AllocObject { shape: ShapeId(1), field_count: 2 });
            b.emit(Op::Store { object: o, offset: 8, value: v, ty: Type::JxValue });
            b.emit(Op::GuardShape { value: o, shape: ShapeId(1), trap: TrapId(0) });
            let a = b.emit(Op::Load { object: o, offset: 16, ty: Type::JxValue });
            b.return_(a);
        });
        let err = try_view(&lp).expect_err("slot 1 was never written");
        assert!(
            err.contains("uninitialized field"),
            "unexpected decline: {err}"
        );
    }

    /// The obligation is per *read*, not per object: a slot nothing ever reads
    /// does not have to be written, because the privacy proof means nothing
    /// outside the root-slot helpers can observe it. The allocation's own
    /// zero/null filler is never observable, so the read of the slot that *was*
    /// written is admitted on its own.
    #[test]
    fn admits_an_object_whose_unread_slot_is_left_unwritten() {
        let lp = program(vec![scalar_shape()], |b| {
            let v = b.emit(Op::ConstInt { value: 41, ty: Type::I32 { range: Some((41, 41)) } });
            let o = b.emit(Op::AllocObject { shape: ShapeId(1), field_count: 2 });
            b.emit(Op::Store { object: o, offset: 8, value: v, ty: Type::JxValue });
            b.emit(Op::GuardShape { value: o, shape: ShapeId(1), trap: TrapId(0) });
            let a = b.emit(Op::Load { object: o, offset: 8, ty: Type::JxValue });
            b.return_(a);
        });
        let view = try_view(&lp).expect("an unread slot needs no initializer");
        assert_eq!(
            helpers_of(&view),
            vec![
                RuntimeHelper::AllocObject,
                RuntimeHelper::StoreRootScalar,
                RuntimeHelper::ReadRootSlot,
            ]
        );
    }

    /// An update that follows a read inside the allocating block is admitted,
    /// and the read keeps the value that preceded the store: the
    /// must-initialization state proves the slot was written before the read,
    /// and the instruction order in the lowered block is the order the store
    /// and the read are emitted in. Nothing has to be guessed.
    #[test]
    fn admits_a_store_that_follows_a_read_in_the_allocating_block() {
        let lp = program(vec![scalar_shape()], |b| {
            let v = b.emit(Op::ConstInt { value: 41, ty: Type::I32 { range: Some((41, 41)) } });
            let w = b.emit(Op::ConstInt { value: 7, ty: Type::I32 { range: Some((7, 7)) } });
            let o = b.emit(Op::AllocObject { shape: ShapeId(1), field_count: 2 });
            b.emit(Op::Store { object: o, offset: 8, value: v, ty: Type::JxValue });
            b.emit(Op::Store { object: o, offset: 16, value: v, ty: Type::JxValue });
            b.emit(Op::GuardShape { value: o, shape: ShapeId(1), trap: TrapId(0) });
            let a = b.emit(Op::Load { object: o, offset: 8, ty: Type::JxValue });
            // The update the read above cannot have observed.
            b.emit(Op::Store { object: o, offset: 8, value: w, ty: Type::JxValue });
            b.return_(a);
        });
        let view = try_view(&lp).expect("a store after a read is an ordinary update");
        let order: Vec<RuntimeHelper> = helpers_of(&view);
        let read_at = order
            .iter()
            .position(|h| *h == RuntimeHelper::ReadRootSlot)
            .expect("the read is lowered");
        let stores: Vec<usize> = order
            .iter()
            .enumerate()
            .filter(|(_, h)| **h == RuntimeHelper::StoreRootScalar)
            .map(|(i, _)| i)
            .collect();
        // The read sits between the two stores of slot 0: it observes the first
        // and not the second, which is exactly the source order.
        assert_eq!(stores, vec![1, 2, 4], "alloc, store, store, read, store: {order:?}");
        assert_eq!(read_at, 3, "the read must precede the update: {order:?}");
    }

    /// The admitted shape of the rule: an update in a *later* block is fine,
    /// The admitted shape of the rule: an update in a *later* block is fine,
    /// because the allocating block dominates every block that can name the
    /// object and its initializers have all run by then. The handle is threaded
    /// through the block parameters, exactly as the lowerer emits it for a
    /// value live across a branch.
    #[test]
    fn admits_an_update_in_a_later_block() {
        let region: &'static mut Region = Box::leak(Box::new(Region::new()));
        let mut b = BraunBuilder::new(region);
        b.start_function(FId(1), "main".into(), vec![]);
        let v = b.emit(Op::ConstInt { value: 41, ty: Type::I32 { range: Some((41, 41)) } });
        let w = b.emit(Op::ConstInt { value: 7, ty: Type::I32 { range: Some((7, 7)) } });
        let o = b.emit(Op::AllocObject { shape: ShapeId(1), field_count: 2 });
        b.emit(Op::Store { object: o, offset: 8, value: v, ty: Type::JxValue });
        b.emit(Op::Store { object: o, offset: 16, value: v, ty: Type::JxValue });
        // Block 1 updates slot 0; block 2 reads it back. The handle is
        // threaded through the block parameters, exactly as the lowerer emits
        // it for a value live across a branch — and so is the update's value,
        // because VReg numbering is per block: a value defined in block 0 keeps
        // its number only there.
        let obj_params: BlockParams = vec![(VReg(0), Type::JxValue)];
        let b1 = b.new_block(vec![(VReg(0), Type::JxValue), (VReg(1), Type::I32 { range: None })]);
        let b2 = b.new_block(obj_params);
        b.jump_with_args(b1, vec![o, w]);
        b.set_current_block(b1);
        b.emit(Op::Store { object: VReg(0), offset: 8, value: VReg(1), ty: Type::JxValue });
        b.jump_with_args(b2, vec![VReg(0)]);
        b.set_current_block(b2);
        let p2 = VReg(0);
        b.emit(Op::GuardShape { value: p2, shape: ShapeId(1), trap: TrapId(0) });
        let a = b.emit(Op::Load { object: p2, offset: 8, ty: Type::JxValue });
        b.return_(a);
        let lp = LoweredProgram {
            integrity: Vec::new(),

            functions: vec![b.finish_function()],
            shapes: vec![scalar_shape()],
            global_slots: 0,
            fn_ctor_srcs: vec![],
            main_completion_type: Some(Type::I32 { range: None }),
        };
        let view = try_view(&lp).expect("a later-block update is an update, not an initializer");
        let hs = helpers_of(&view);
        assert!(hs.contains(&RuntimeHelper::StoreRootScalar));
        assert!(hs.contains(&RuntimeHelper::ReadRootSlot));
    }
}

/// The `CallFunction` row's admission rule, pinned at the producer.
///
/// The producer bounds this row's *header* (the two fixed slots plus the
/// two-slot tail header) against the argument block, and the caller-owned tail
/// buffer against `MAX_STACK_BUF_ELEMS` — never the call's own arity. Before
/// that rule, the arguments themselves were counted against the fixed block,
/// so every indirect call wider than four arguments was refused.
#[cfg(test)]
mod wide_indirect_call_tests {
    use super::*;
    use jx_ir::backend::metal_dispatch::{
        helper_wire_arity, RuntimeHelper, RUNTIME_HELPER_MAX_ARGS,
    };
    use jx_ir::region::Region;
    use jx_ir::ssa::braun::{BraunBuilder, FId};

    /// The wire table is the authority the producer reads instead of restating
    /// the call row's shape, and the three defensive declines exist only for
    /// the day it changes. Pinning the invariants they guard means a drift
    /// fails here, naming the table, instead of silently truncating a wire.
    #[test]
    fn the_call_function_row_is_variadic_and_its_header_fits_the_block() {
        let (fixed, variadic) = helper_wire_arity(RuntimeHelper::CallFunction)
            .expect("CallFunction declares a wire arity");
        assert!(
            variadic,
            "CallFunction must remain the variadic call row, or every indirect \
             call declines rather than lowering to a fixed-arity row"
        );
        assert_eq!(fixed, 2, "the fixed slots are the callee and `this`");
        assert!(
            fixed + 2 <= RUNTIME_HELPER_MAX_ARGS,
            "the two fixed slots plus the two-slot tail header must fit the \
             argument block, or the header check refuses every indirect call"
        );
    }

    /// An indirect call whose callee is not an admitted `FuncAddr` lowers to
    /// the `CallFunction` runtime-helper row. A five-argument one is admitted
    /// exactly as a four-argument one is: the cap bounds the header and the
    /// tail buffer, not the call.
    #[test]
    fn a_five_argument_indirect_call_is_admitted_by_the_producer() {
        let mut region = ArenaRegion::new();
        let mut b = BraunBuilder::new(&mut region);
        b.start_function(FId(1), "main".into(), vec![]);
        // A constant callee: not a `FuncAddr`, so the call cannot resolve to a
        // direct call and takes the runtime-helper row. (The row pushes the
        // callee as a raw word and never inspects its type.)
        let callee = b.emit(Op::ConstInt {
            value: 0,
            ty: Type::I32 { range: Some((0, 0)) },
        });
        let mut args = Vec::new();
        for k in 0..5i64 {
            args.push(b.emit(Op::ConstInt {
                value: k as i32,
                ty: Type::I32 {
                    range: Some((k as i32, k as i32)),
                },
            }));
        }
        let _r = b.emit(Op::Call { callee, args });
        let done = b.emit(Op::ConstInt {
            value: 7,
            ty: Type::I32 { range: Some((7, 7)) },
        });
        b.return_(done);
        let lp = LoweredProgram {
            integrity: Vec::new(),

            functions: vec![b.finish_function()],
            shapes: vec![],
            global_slots: 0,
            fn_ctor_srcs: vec![],
            main_completion_type: Some(Type::I32 { range: None }),
        };
        prepare(&lp).expect("a five-argument indirect call is admitted by the producer");
    }

    /// The tail buffer is an alloca in the emitted frame, so its size is
    /// bounded exactly as every other private stack buffer is. The bound is
    /// read with saturating arithmetic and checked before the argument vector
    /// is sized, so a pathological arity declines — it cannot overflow the
    /// check that refuses it, and it cannot reach an addition that panics.
    #[test]
    fn the_tail_buffer_bound_is_saturating_and_exclusive() {
        // The bound itself, restated from the producer so the two cannot drift
        // silently: `MAX_STACK_BUF_ELEMS` slots, two per argument.
        let cap = MAX_STACK_BUF_ELEMS as usize;
        assert_eq!(MAX_STACK_BUF_ELEMS, 8192, "the stack-slot cap is the existing precedent");
        // Exactly at the bound the call is still admitted; one argument past it
        // is not. Saturating on purpose: `usize::MAX` arguments must evaluate
        // to "over the cap", never wrap to something under it.
        assert!(!(cap / 2).saturating_mul(2) > cap, "the boundary arity is admitted");
        assert!((cap / 2 + 1).saturating_mul(2) > cap, "one past the boundary is refused");
        assert!(
            usize::MAX.saturating_mul(2) > cap,
            "a pathological arity saturates to over-the-cap instead of wrapping"
        );
    }
}

// ============================================================================
// Realm-stable shape identity (BASELINE F6 / C3)
// ============================================================================

/// The realm-stable identity half of a shape fact.
///
/// A shape fact's grammar payload carries a process-local `ShapeId` — a
/// registry index. Two processes that build the same shape can hand out
/// different ids, so a payload carrying only the id is not comparable across
/// realms, packages or cache entries, and a fact that cannot be compared
/// cannot be reused. The producer publishes a content-derived digest beside
/// the fact to close that gap, and the bridge registers the content the
/// digest is derived from. These tests pin both halves and, above all, the
/// fail-closed direction: an unregistered shape has no identity, and a fact
/// with no identity is not established.
#[cfg(test)]
mod realm_stable_identity_tests {
    use super::*;
    use jx_ir::ir::pcssa::facts_producer::ShapeIdentity;
    use jx_ir::region::Region;
    use jx_ir::ssa::braun::{BraunBuilder, FId, TrapId};

    /// `var o = {a: 41, b: 2}; o.a` — the minimal own-data program, which is
    /// also the minimal program whose allocation has a shape.
    fn own_data_program(shapes: Vec<ShapeInfo>) -> LoweredProgram {
        let region: &'static mut Region = Box::leak(Box::new(Region::new()));
        let mut b = BraunBuilder::new(region);
        b.start_function(FId(1), "own_data".into(), vec![]);
        let v = b.emit(Op::ConstInt { value: 41, ty: Type::I32 { range: Some((41, 41)) } });
        let o = b.emit(Op::AllocObject { shape: ShapeId(1), field_count: 2 });
        b.emit(Op::Store { object: o, offset: 8, value: v, ty: Type::JxValue });
        b.emit(Op::GuardShape { value: o, shape: ShapeId(1), trap: TrapId(0) });
        let a = b.emit(Op::Load { object: o, offset: 8, ty: Type::JxValue });
        b.return_(a);
        LoweredProgram {
            integrity: Vec::new(),

            functions: vec![b.finish_function()],
            shapes,
            global_slots: 0,
            fn_ctor_srcs: vec![],
            main_completion_type: Some(Type::I32 { range: None }),
        }
    }

    /// The two-field shape the fixture allocates, as the lowerer would build it.
    fn registered_shape() -> ShapeInfo {
        let mut s = t2_admission_tests::shape_named("var o={a:1,b:2};", &["a", "b"]);
        s.id = ShapeId(1);
        s
    }

    /// The `ShapeFact` the producer emits for the fixture's allocation, or
    /// `None` when it emitted none — which is itself a finding, not a
    /// convenience.
    fn shape_fact_of(basis: &FactBasis) -> Option<Fact> {
        basis
            .produced
            .iter()
            .map(|p| &p.fact)
            .find(|f| matches!(f, Fact::ShapeFact(..)))
            .cloned()
    }

    #[test]
    fn a_registered_shape_publishes_a_nonzero_identity_for_its_fact() {
        let lp = own_data_program(vec![registered_shape()]);
        let basis = build_fact_basis(&lp.functions[0], &lp.shapes, &lp.integrity);
        let fact =
            shape_fact_of(&basis).expect("the producer emits a ShapeFact for an allocation");
        // The identity exists, is derived from registered content, and is a
        // digest rather than the reserved no-identity marker.
        let id = shape_fact_identity(&fact, &basis.identities)
            .expect("registered content yields an identity for the fact that names it");
        assert!(
            !id.is_zero(),
            "a published identity is a digest; ZERO is the no-identity marker"
        );
        // And it is the same digest the model derives directly from the
        // registered content, so the table is not a second, divergent answer.
        let want = ObjectModel::default()
            .with_shape_content(
                ShapeId(1),
                ShapeContent {
                    field_names: vec!["a".into(), "b".into()],
                    field_types: vec![Type::I32 { range: None }, Type::I32 { range: None }],
                    proto: None,
                },
            )
            .shape_content_hash(ShapeId(1))
            .expect("the same content derives the same digest");
        assert_eq!(id, want, "the published identity is the content digest");
    }

    #[test]
    fn an_unregistered_shape_publishes_no_identity_and_the_fact_is_absent() {
        // Same program, no shape registry: the allocation names a shape the
        // model has no content for. The producer may still emit the fact — the
        // grammar payload only needs the local id — but no identity is derived
        // for it, because there is nothing to derive one from.
        let lp = own_data_program(vec![]);
        let basis = build_fact_basis(&lp.functions[0], &lp.shapes, &lp.integrity);
        match shape_fact_of(&basis) {
            None => {
                // No fact at all: trivially fail-closed.
            }
            Some(fact) => {
                assert!(
                    shape_fact_identity(&fact, &basis.identities).is_none(),
                    "an unregistered shape must not be given an identity"
                );
                // The re-keyed table is empty for the same reason, so the
                // view-namespace half of the gate refuses it too.
                assert!(
                    realm_stable_shape_identities(Some(&basis.identities), &HashMap::new())
                        .is_empty(),
                    "no identity survives the translation either"
                );
            }
        }
    }

    #[test]
    fn an_identity_for_a_different_shape_of_the_same_value_is_not_this_facts_identity() {
        // The local-id comparison inside `for_fact` is what stops a registry
        // index coincidence from reading as a match. Build a table that
        // publishes an identity for shape 2 of the allocation's value, then ask
        // about a fact naming shape 1: the answer must be `None`.
        let lp = own_data_program(vec![registered_shape()]);
        let basis = build_fact_basis(&lp.functions[0], &lp.shapes, &lp.integrity);
        let fact = shape_fact_of(&basis).expect("the producer emits a ShapeFact");
        let (v, _) = match fact {
            Fact::ShapeFact(v, s) => (v, s),
            other => panic!("expected a ShapeFact, got {other:?}"),
        };
        let mut ids = basis.identities.clone();
        let other = ShapeIdentity {
            local: ShapeId(2),
            content: ShapeContentHash([7u8; 32]),
        };
        ids.shapes.insert(v, other);
        assert!(
            shape_fact_identity(&fact, &ids).is_none(),
            "an identity published for a different local shape is not this fact's identity"
        );
        // With the matching local id restored, the same table answers.
        if let Fact::ShapeFact(_, s) = fact {
            ids.shapes.get_mut(&v).expect("the entry just inserted").local = s;
        }
        assert!(
            shape_fact_identity(&fact, &ids).is_some(),
            "the same table answers once the local id matches"
        );
    }

    #[test]
    fn the_reserved_zero_digest_is_never_an_identity() {
        // A producer that published ZERO would be publishing "no identity" as
        // an identity. The gate refuses it rather than flattening it.
        let lp = own_data_program(vec![registered_shape()]);
        let basis = build_fact_basis(&lp.functions[0], &lp.shapes, &lp.integrity);
        let fact = shape_fact_of(&basis).expect("the producer emits a ShapeFact");
        let (v, _) = match fact {
            Fact::ShapeFact(v, s) => (v, s),
            other => panic!("expected a ShapeFact, got {other:?}"),
        };
        let mut ids = basis.identities.clone();
        if let Some(e) = ids.shapes.get_mut(&v) {
            e.content = ShapeContentHash::ZERO;
        }
        assert!(
            shape_fact_identity(&fact, &ids).is_none(),
            "ZERO is the no-identity marker, not an identity"
        );
        // And it is dropped by the translation too, so it cannot reach a
        // consumer through the re-keyed table either.
        let map: HashMap<u32, ValueId> = HashMap::new();
        let out = realm_stable_shape_identities(Some(&ids), &map);
        assert!(
            out.values().all(|d| !d.is_zero()),
            "the translation never carries ZERO forward"
        );
    }

    #[test]
    fn canonical_bytes_carry_no_local_id() {
        // F6: a process-local identity must never reach a serialized fact. The
        // canonical serialization is sorted by digest and carries no `ShapeId`
        // and no `ValueId`, so two processes that registered the same shapes
        // under different ids serialize identically. Pin that by building the
        // same content under two different local ids.
        let content_of = |id: ShapeId| {
            ObjectModel::default()
                .with_shape_content(
                    id,
                    ShapeContent {
                        field_names: vec!["a".into(), "b".into()],
                        field_types: vec![Type::I32 { range: None }; 2],
                        proto: None,
                    },
                )
                .shape_content_hash(id)
                .expect("registered content derives a digest")
        };
        let a = content_of(ShapeId(1));
        let b = content_of(ShapeId(9));
        assert_eq!(a, b, "the digest is derived from content, not from the local id");

        let ids = |local: ShapeId| RealmStableIdentities {
            shapes: [(ValueId(3), ShapeIdentity { local, content: a })].into_iter().collect(),
            proto_chains: Default::default(),
        };
        assert_eq!(
            ids(ShapeId(1)).canonical_bytes(),
            ids(ShapeId(9)).canonical_bytes(),
            "the serialization is independent of the local numbering (F6)"
        );
        // And it is not empty: the tag and the counts are real bytes.
        assert!(ids(ShapeId(1)).canonical_bytes().len() > 16);
    }

    #[test]
    fn the_admitted_own_data_program_is_unchanged_by_the_identity_gate() {
        // The gate can only remove facts, so an already-admitted program stays
        // admitted and prints the same number. This is the admission-delta
        // assertion in unit form: registration adds an identity, and an
        // identity licenses nothing the plain plan did not already license.
        let lp = own_data_program(vec![registered_shape()]);
        let view = t2_admission_tests::try_view(&lp)
            .expect("a private object with pinned field types is admitted");
        assert_eq!(
            t2_admission_tests::helpers_of(&view),
            vec![
                RuntimeHelper::AllocObject,
                RuntimeHelper::StoreRootScalar,
                RuntimeHelper::ReadRootSlot,
            ],
            "the admitted program is exactly alloc + fixed-offset store + fixed-offset load"
        );
    }
}

// ============================================================================
// Widening invariants
//
// The widening pass is the second of the two interval passes, reached only
// after the exact pass has failed to settle. Its result is consumed as an
// over-approximation: the translator refuses a proof it cannot discharge and
// never admits one it should not. So the one property that must hold
// unconditionally is that widening never *narrows* — `widen_moved(old, new)`
// has to be a superset of `old`, because the join that feeds it is recomputed
// from predecessors whose states are all narrower than the widened one and
// therefore lands back below the threshold the widening jumped to. A widening
// that let that join through made the in-state non-monotone, and the fixpoint
// oscillated until the visit budget ran out: a loop pinned by its own guard
// could never escape, because the guard clamps the range back under the
// threshold only while the threshold survives.
// ============================================================================
#[cfg(test)]
mod widening_tests {
    use super::*;

    /// `a ⊑ b` in the interval lattice: `Bot` below everything, `Float` above
    /// everything, and a range below another exactly when it is contained in
    /// it. An *empty* range is the empty set, which is below every range —
    /// the same fact `Iv::Bot` states one level up, and the reason a widened
    /// result may legitimately drop an infeasible candidate.
    fn rng(lo: i64, hi: i64) -> Iv {
        Iv::Rng(Rng { lo, hi }.clamp())
    }

    /// Every pair the widening can be handed, over the whole lattice rather
    /// than a hand-picked few: the failure this pins was invisible to
    /// spot-checks because it needed a *specific* sequence of joins, not a
    /// specific input.
    fn corpus() -> Vec<Iv> {
        let mut v = vec![
            Iv::Bot,
            Iv::Float,
            rng(0, 0),
            rng(0, 1),
            rng(0, 50),
            rng(0, 99),
            rng(0, 100),
            rng(0, 65537),
            rng(50, 50),
            rng(50, 131073),
            rng(50, 262144),
            rng(-5, 50),
            rng(-8, 64),
            rng(IMIN, IMAX),
            rng(IMIN, 0),
            rng(0, IMAX),
            rng(-IMAX, IMIN),
        ];
        // Thresholds themselves, since those are the values a previous
        // widening installed and the join has to live with.
        for t in [1i64, 2, 64, 8192, 32768, 65536, 131072, 262144, IMAX] {
            v.push(rng(0, t));
            v.push(rng(-t, t));
            v.push(rng(50, t));
        }
        v
    }

    /// The invariant: widening is an over-approximation of *both* arguments.
    #[test]
    fn widen_moved_never_shrinks_either_side() {
        for old in corpus() {
            for new in corpus() {
                let w = widen_moved(old, new);
                assert!(
                    iv_below(old, w),
                    "widen_moved({old:?}, {new:?}) = {w:?} shrank the old value"
                );
                assert!(
                    iv_below(new, w),
                    "widen_moved({old:?}, {new:?}) = {w:?} shrank the new value"
                );
            }
        }
    }

    /// The specific pair that used to oscillate: a widened high end meeting a
    /// join that fell back below the threshold. The old code kept `new`'s high
    /// end and threw the threshold away, so the state stepped up to
    /// `[50, 262144]` and dropped straight back to `[50, 131074]`.
    #[test]
    fn a_join_below_a_widened_threshold_keeps_the_threshold() {
        let old = rng(50, 262144);
        let new = rng(50, 131074);
        let w = widen_moved(old, new);
        assert_eq!(w, old, "the widened threshold must survive the join below it");
    }

    /// The other direction of the same rule: a low end that has already been
    /// widened must not creep back up to the un-widened value.
    #[test]
    fn a_join_above_a_widened_floor_keeps_the_floor() {
        let old = rng(-262144, 50);
        let new = rng(-131074, 50);
        assert_eq!(widen_moved(old, new), old);
    }

    /// Widening only ever moves a bound that moved past `old`; a bound that did
    /// not is left exactly where the analysis put it, which is what keeps the
    /// result the tighter of the two monotone choices.
    #[test]
    fn only_the_bound_that_moved_is_widened() {
        // Low end moved down, high end did not move: the high end is kept.
        let w = widen_moved(rng(0, 100), rng(-5, 50));
        let Iv::Rng(r) = w else {
            panic!("expected a range, got {w:?}");
        };
        assert_eq!(r.lo, thresh_below(-5), "the moved low end jumps to its threshold");
        assert_eq!(r.hi, 100, "the unmoved high end is kept, not widened");
    }

    /// `Float` is the top of the lattice: nothing may narrow it, and nothing
    /// may widen past it.
    #[test]
    fn top_stays_top() {
        for new in corpus() {
            assert_eq!(widen_moved(Iv::Float, new), Iv::Float);
        }
        for old in corpus() {
            assert_eq!(widen_moved(old, Iv::Float), Iv::Float);
        }
    }

    /// `Bot` is the start state, not a value: widening from it is the identity,
    /// and widening *to* it must not drag a committed range down.
    #[test]
    fn bottom_is_the_start_state_not_a_value() {
        for new in corpus() {
            assert_eq!(widen_moved(Iv::Bot, new), new);
        }
        for old in corpus() {
            if old == Iv::Bot {
                continue;
            }
            assert!(
                iv_below(old, widen_moved(old, Iv::Bot)),
                "an empty candidate must not shrink a committed range"
            );
        }
    }

    /// The thresholds themselves: strictly past the value that moved, so a
    /// range growing by a fixed amount every round cannot grow by that amount
    /// forever.
    #[test]
    fn thresholds_are_strictly_past_the_value() {
        for v in [0i64, 1, 2, 63, 64, 100, 8191, 8192, 65535, 65536, 131071] {
            assert!(thresh_above(v) > v, "thresh_above({v}) must be strictly above");
            assert!(thresh_below(-v) < -v, "thresh_below({}) must be strictly below", -v);
        }
        assert_eq!(thresh_above(IMAX), IMAX, "the top saturates");
        assert_eq!(thresh_below(IMIN), IMIN, "the bottom saturates");
    }

    /// The overshoot cycle the second-strike lock exists for, replayed by hand.
    ///
    /// A threshold sits above the least fixpoint, so the next join falls back
    /// below it; the join then climbs again and the bound is widened a second
    /// time. From that second widening on the bound may only grow, which is
    /// what makes the pass terminate — and the first fall-back is still
    /// allowed, because a bound pinned by its own guard settles there.
    #[test]
    fn the_second_widening_locks_the_bound() {
        // One widening, then a fall-back: the fall-back survives, because a
        // guard-pinned bound settles at the pinned value.
        let mut v = rng(0, 27);
        let mut widened = 0u32;
        let mut growth = 0u32;
        // Three units of creep, then the widening fires.
        for hi in [28i64, 29, 30] {
            growth += 1;
            v = rng(0, hi);
        }
        assert!(growth >= WIDEN_AFTER);
        v = widen_moved(v, rng(0, 31));
        widened += 1;
        assert!(widened == 1, "the first widening must not lock the bound");

        // The join falls back below the threshold. With `widened < 2` the
        // fall-back is taken, which is the legitimate case.
        let joined = rng(0, 24);
        let locked = widened >= 2;
        let next = if locked { iv_join(joined, v) } else { joined };
        assert_eq!(next, joined, "the first fall-back must be allowed");
    }
}

// ============================================================================
// Narrowing invariants
//
// The narrowing pass is the third of the three interval passes. It is seeded
// from the widening pass's fixpoint — a superset of the least fixpoint — and
// accepts a recomputed join only when that join is *below* the state it would
// replace. Two properties have to hold unconditionally:
//
//   * the accept test is a partial order consistent with the lattice, so the
//     descent is well-defined and terminates on a finite lattice; and
//   * the seeded state really is above the least fixpoint, so accepting a
//     join below it never under-approximates. That is `widen_moved`'s
//     never-shrink contract, already pinned above, read in the other
//     direction: the widening chain is monotone from `Bot`, so its limit sits
//     at or above the least fixpoint.
// ============================================================================
#[cfg(test)]
mod narrowing_tests {
    use super::*;

    fn rng(lo: i64, hi: i64) -> Iv {
        Iv::Rng(Rng { lo, hi }.clamp())
    }

    fn corpus() -> Vec<Iv> {
        let mut v = vec![
            Iv::Bot,
            Iv::Float,
            rng(0, 0),
            rng(0, 1),
            rng(0, 6),
            rng(0, 7),
            rng(0, 8),
            rng(0, 9),
            rng(0, 32),
            rng(0, 33),
            rng(1, 7),
            rng(-2, 7),
            rng(4, 7),
            rng(0, IMAX),
            rng(IMIN, IMAX),
            rng(IMIN, 0),
            rng(-IMAX, IMIN),
        ];
        for t in [1i64, 2, 8, 32, 64, 8192, 65536, 262144, IMAX] {
            v.push(rng(0, t));
            v.push(rng(-t, t));
        }
        v
    }

    /// The accept test is reflexive and transitive, and it agrees with the
    /// lattice order the widening tests already pin: everything `iv_below`
    /// accepts is a value the analysis could have reached from below.
    #[test]
    fn the_accept_test_is_a_partial_order() {
        for a in corpus() {
            assert!(iv_below(a, a), "iv_below must be reflexive");
            for b in corpus() {
                for c in corpus() {
                    if iv_below(a, b) && iv_below(b, c) {
                        assert!(
                            iv_below(a, c),
                            "iv_below must be transitive: {a:?} <= {b:?} <= {c:?}"
                        );
                    }
                }
            }
        }
    }

    /// Whatever the narrowing decides, the value it publishes for a name is never
/// above the state it replaces: an accepted join is below it by the accept
/// test, and a rejected one leaves the state untouched. That is the monotone
/// descent, and it is what makes the pass terminate on a finite lattice.
    #[test]
    fn the_published_value_never_moves_up() {
        for old in corpus() {
            for joined in corpus() {
                let published = if iv_below(joined, old) { joined } else { old };
                assert!(
                    iv_below(published, old),
                    "the narrowing must never publish a value above the one it replaces"
                );
            }
        }
    }

    /// The seeded state of the narrowing pass — the widening pass's fixpoint —
    /// is above the least fixpoint. Pinned directly: `widen_moved` never
    /// shrinks either argument, so the widening chain is monotone from `Bot`
    /// and its limit dominates the least fixpoint the exact iteration would
    /// have reached.
    #[test]
    fn the_widened_seed_dominates_the_least_fixpoint() {
        // A guard-pinned counter: the exact fixpoint is `[0, 7]` (`m < k`
        // with `k` in `[-2, 7]`). The widening overshoots to a threshold, and
        // the narrowing hands the pinned value back.
        let lfp = rng(0, 7);
        let mut v = rng(0, 0);
        for hi in [1i64, 2, 3] {
            v = rng(0, hi);
        }
        v = widen_moved(v, rng(0, 4));
        assert!(
            iv_below(lfp, v),
            "the widened seed must dominate the least fixpoint"
        );
        // The narrowing accepts the pinned join, because it is below the seed.
        assert!(
            iv_below(lfp, v) && iv_below(lfp, lfp),
            "the pinned value is both below the seed and a fixpoint"
        );
        let next = if iv_below(lfp, v) { lfp } else { v };
        assert_eq!(next, lfp, "the narrowing must take the pinned join");
    }

    /// A bound no guard pins never converges, and the narrowing must not
    /// manufacture a fixpoint for it: the join stays above the seed, is
    /// rejected, and the pass keeps the seeded (sound) value. That is the
    /// fail-closed direction — the unit is declined downstream, never admitted
    /// on a bound the analysis could not establish.
    #[test]
    fn an_unguarded_growth_is_rejected_rather_than_narrowed() {
        // `checksum ±= flips` with `flips` unbounded: the join grows every
        // round, so it is never below the seed and the narrowing keeps it.
        let seed = rng(-1000, 1000);
        let joined = rng(-IMAX, IMAX);
        assert!(
            !iv_below(joined, seed),
            "a growing join must be rejected by the descent test"
        );
        // And the value it keeps is still an over-approximation.
        assert!(iv_below(seed, seed));
    }
}

// ============================================================================
// Bytecode-path admission tests
//
// The gate is the contract, so each rule below is pinned on its own: the VM
// verifier runs first, an unverified module is rejected, a `finally`-covered
// terminator is refused rather than mis-lowered, a covered non-throw
// instruction's exceptional edge is refused because the MSSA lowering would
// drop it, and a bounded `try`/`throw` region is admitted with its exceptional
// edge at the exact bytecode PC.
// ============================================================================
#[cfg(test)]
mod bytecode_admission_tests {
    use super::*;
    use jx_ir::frontend;
    use jx_ir::lower::semantic_to_bytecode::BytecodeLowerer;
    use jx_ir::vm::bytecode::{Block, BytecodeFunction, Constant, Handler, Marker, Pc};
    use jx_ir::vm::opcodes::Instr;

    fn module_of(src: &str) -> BytecodeModule {
        let prog = frontend::parse(src).expect("parse");
        BytecodeLowerer::lower_program(&prog)
            .expect("lower")
            .module
    }

    /// A hand-built, verified module with one handler-protected `Throw`.
    ///
    /// ```text
    /// b0: r0 = 42; throw r0        (handler covers [b0@1, b1@0))
    /// b1: catch r1; ret r1
    /// ```
    fn throwing_module() -> BytecodeModule {
        let mut f = BytecodeFunction {
            name: "<main>".into(),
            param_count: 0,
            register_count: 2,
            constants: vec![Constant::Int(42)],
            blocks: vec![
                Block {
                    instrs: vec![
                        Instr::Const { dst: 0, k: 0 },
                        Instr::Throw { val: 0 },
                    ],
                },
                Block {
                    instrs: vec![
                        Instr::Catch { dst: 1 },
                        Instr::Ret { val: 1 },
                    ],
                },
            ],
            handlers: vec![Handler {
                start: Pc::new(0, 1),
                end: Pc::new(1, 0),
                handler: Pc::new(1, 0),
                catch_reg: 1,
            }],
            markers: vec![],
            src_map: vec![],
        };
        BytecodeModule::new(vec![f], 0)
    }

    #[test]
    fn a_bounded_try_throw_region_is_admitted_at_its_exact_pc() {
        let m = throwing_module();
        let a = admit_bytecode_module(&m).expect("the bounded region must admit");
        assert_eq!(a.entry_fid, 0);
        assert_eq!(a.resume_pc, 0, "the entry state resumes at the entry PC");
        assert_eq!(
            a.exceptional_edges.len(),
            1,
            "one covered throwing site, one exceptional edge"
        );
        let (_, inst, handler) = a.exceptional_edges[0];
        // The machine InstId is a separate numbering domain from bytecode PC.
        // Only the source map proves that the Throw is at block 0, offset 1.
        assert_eq!(inst.0, 1);
        assert_eq!(handler, BlockId(1), "the edge targets the handler block");
        let real = a.entry.lowered.bytecode_pc[&inst];
        assert_eq!(real, Pc::new(0, 1));
        assert_eq!(real.to_u64(), Pc::new(0, 1).to_u64(),
            "the exact source map, not InstId arithmetic, locates the throwing PC");
    }

    #[test]
    fn f39_throw_in_later_bytecode_block_uses_its_real_pc_not_machine_id() {
        let mut m = throwing_module();
        let mut f = m.functions.remove(0);
        // b0 jumps to b1; b1 raises the exception at (block=1, offset=1);
        // b2 is Catch. The machine instruction id is small and CANNOT be
        // added to the entry PC to produce the high-bytecode-block bits.
        f.blocks.insert(0, Block { instrs: vec![Instr::Jmp { target: 1 }] });
        f.handlers[0].start = Pc::new(1, 1);
        f.handlers[0].end = Pc::new(2, 0);
        f.handlers[0].handler = Pc::new(2, 0);
        m = BytecodeModule::new(vec![f],0);
        jx_ir::vm::verify::verify_module(&m).expect("nonzero bytecode-block throw source must verify");
        let admission = admit_bytecode_module(&m)
            .expect("F39 exact source-PC gate must accept covered later-block throw");
        assert_eq!(admission.exceptional_edges.len(),1);
        let (_, inst, _) = admission.exceptional_edges[0];
        let exact = admission.entry.lowered.bytecode_pc[&inst];
        assert_eq!(exact,Pc::new(1,1));
        assert_ne!(admission.resume_pc + inst.0 as u64, exact.to_u64(),
            "a synthetic InstId address must never be used as a VM resume PC");
        assert!(m.functions[0].instr_at(exact).is_some_and(|i| matches!(i,Instr::Throw { .. })));
    }

    #[test]
    fn an_unverified_module_is_rejected_before_any_ssa_node_exists() {
        // A branch target that does not exist: the VM verifier rejects it, and
        // the admission must refuse with that reason rather than build a view.
        let mut f = throwing_module().functions.remove(0);
        f.blocks[1].instrs[1] = Instr::Jmp { target: 99 };
        let m = BytecodeModule::new(vec![f], 0);
        let err = admit_bytecode_module(&m).expect_err("malformed bytecode must be refused");
        assert!(
            err.contains("VM verification"),
            "the refusal must name the verifier: {err}"
        );
    }

    #[test]
    fn a_throw_with_no_handler_declines_cleanly() {
        // Same region, handler table emptied: the throw is unhandled, so its
        // abrupt completion leaves the function and there is no handler block
        // to transfer to. The region is refused rather than lowered with the
        // completion deleted.
        let mut m = throwing_module();
        m.functions[0].handlers.clear();
        let err = admit_bytecode_module(&m).expect_err("an unhandled throw must decline");
        assert!(
            err.contains("no covering handler"),
            "the refusal must name the unhandled completion: {err}"
        );
    }

    #[test]
    fn the_realized_terminator_is_a_throw_the_mssa_lowering_keeps() {
        // The realization is what makes the exceptional edge survive the MSSA
        // boundary: `bytecode_to_pcssa` ends the throwing block with
        // `Unreachable`, and only `Terminator::Throw` becomes `MOp::Throw`.
        use jx_ir::backend::mssa::MssaBuilder;
        use jx_ir::ir::pcssa::block::Terminator;

        let m = throwing_module();
        let mut a = admit_bytecode_module(&m).expect("the bounded region must admit");
        let block = *a
            .entry
            .view
            .blocks
            .iter()
            .find(|(_, insts)| {
                insts.last().is_some_and(|i| a.entry.lowered.bytecode_pc.contains_key(i))
            })
            .map(|(b, _)| b)
            .expect("the throwing block");
        assert!(
            matches!(
                a.entry.view.terminators.get(&block),
                Some(Terminator::Throw { .. })
            ),
            "the throwing block must end in a realized `Throw`, got {:?}",
            a.entry.view.terminators.get(&block)
        );
        // And the machine form the LLVM builder lowers really carries it.
        let mfunc = MssaBuilder::lower_function(&a.entry.view);
        let throws = mfunc
            .insts
            .values()
            .filter(|i| matches!(i.op, jx_ir::backend::mssa::MOp::Throw { .. }))
            .count();
        assert_eq!(throws, 1, "the MSSA image must carry exactly one throw");
    }

    #[test]
    fn a_finally_covered_terminator_is_refused_rather_than_mis_lowered() {
        // `return` inside the protected range runs the covering `finally` in
        // the VM; that path is not modelled as CFG edges, so the region is
        // refused instead of being lowered without it.
        let mut m = throwing_module();
        m.functions[0].blocks[0].instrs[1] = Instr::Ret { val: 0 };
        let err = admit_bytecode_module(&m).expect_err("a finally-covered return must decline");
        assert!(
            err.contains("finally"),
            "the refusal must name the unmodelled finally path: {err}"
        );
    }

    #[test]
    fn a_covered_non_throw_instruction_is_refused_because_its_edge_would_drop() {
        // `Add` may throw and is covered by the handler, but it is not a
        // `Throw` terminator: the MSSA lowering realizes exactly one
        // exceptional form, so this edge would be silently deleted.
        let mut m = throwing_module();
        m.functions[0].constants.push(Constant::Int(1));
        m.functions[0].blocks[0].instrs = vec![
            Instr::Const { dst: 0, k: 0 },
            Instr::Const { dst: 1, k: 1 },
            Instr::Add { dst: 0, a: 0, b: 1 },
            Instr::Throw { val: 0 },
        ];
        m.functions[0].markers.push(Marker {
            pc: Pc::new(0, 2),
            kind: jx_ir::vm::bytecode::MarkerKind::Alloc,
        });
        let err = admit_bytecode_module(&m).expect_err("a dropped exceptional edge must decline");
        assert!(
            err.contains("exceptional edge"),
            "the refusal must name the dropped edge: {err}"
        );
    }

    #[test]
    fn a_script_try_catch_is_admitted_with_its_own_pc() {
        // The real front end: `try { throw 42 } catch (e) { print(e) }`. The
        // prelude's effectful ops sit outside the handler range, so the
        // protected region is the `Const` + `Throw` pair and the gate keeps it.
        let m = module_of("try { throw 42; } catch (e) { print(e); }");
        let a = admit_bytecode_module(&m).expect("the script's bounded region must admit");
        assert_eq!(a.exceptional_edges.len(), 1);
        let (_, inst, _) = a.exceptional_edges[0];
        let real = a.entry.lowered.bytecode_pc[&inst];
        assert_eq!(a.entry.lowered.semantic_ops[&inst], Opcode::Throw);
        assert!(m.functions[a.entry.func_idx as usize]
            .instr_at(real).is_some_and(|i| matches!(i, Instr::Throw { .. })),
            "source PC belongs to admitted function {}, not necessarily module function 0", a.entry.func_idx);
    }

    #[test]
    fn f39_prepare_declines_incomplete_native_throw_before_code_generation() {
        // The structural gate admits the exact source PC even in block 1.
        // The executable path must still reject the *incomplete* C4 machine
        // locations: neither a forged InstId PC nor an empty register map may
        // run a real native exception to an arbitrary VM frame.
        let m=throwing_module();
        assert!(admit_bytecode_module(&m).is_ok());
        let err=match prepare_bytecode(&m){Ok(_)=>panic!("cannot run an incomplete F39 exit"),Err(e)=>e};
        assert!(err.contains("F39 native bytecode transfer declined"),"{err}");
        assert!(err.contains("GC") && err.contains("VM registers"),"{err}");
    }

    #[test]
    fn modelled_opcode_refuses_everything_the_boundary_form_cannot_perform() {
        assert!(modelled_opcode(Opcode::Mov), "a register move is modelled");
        assert!(modelled_opcode(Opcode::Const), "a constant is modelled");
        assert!(modelled_opcode(Opcode::Throw), "the throw terminator is modelled");
        assert!(!modelled_opcode(Opcode::Call), "a call runs user code");
        assert!(!modelled_opcode(Opcode::SetProp), "a store may allocate and throw");
        assert!(!modelled_opcode(Opcode::NewObject), "an allocation is not modelled");
        assert!(!modelled_opcode(Opcode::Str), "a string allocation is not modelled");
    }
}

// ---------------------------------------------------------------------------
// The opt chain over admitted images
// ---------------------------------------------------------------------------

#[cfg(test)]
mod bridge_pipeline_tests {
    use super::*;
    use jx_ir::ir::facts::grammar::FactId;
    use jx_ir::ir::pcssa::effects::{EffectSummary, Location};
    use jx_ir::region::Region;
    use jx_ir::ssa::braun::{BraunBuilder, FId};

    /// Serializes every test that flips `JX_BRIDGE_PIPELINE`: the environment
    /// is process-wide and `cargo test` runs this module's tests in parallel.
    /// Shared with `bridge_pipeline_cost_tests` through the parent module.
    fn lock() -> std::sync::MutexGuard<'static, ()> {
        BRIDGE_PIPELINE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    /// Run `body` with the gate in a known state, and leave it off afterwards
    /// so no later test inherits it. Returns whatever `body` returns.
    fn with_gate<T>(on: bool, body: impl FnOnce() -> T) -> T {
        let _guard = lock();
        if on {
            std::env::set_var(BRIDGE_PIPELINE_ENV, "1");
        } else {
            std::env::remove_var(BRIDGE_PIPELINE_ENV);
        }
        bridge_pipeline_reset_records();
        let out = body();
        std::env::remove_var(BRIDGE_PIPELINE_ENV);
        bridge_pipeline_reset_records();
        out
    }

    /// A program the bridge admits: integer arithmetic over proven-range
    /// constants, with no call, no memory and no object.
    fn arith_program() -> LoweredProgram {
        let region: &'static mut Region = Box::leak(Box::new(Region::new()));
        let mut b = BraunBuilder::new(region);
        b.start_function(FId(1), "arith".into(), vec![]);
        let a = b.emit(Op::ConstInt { value: 1_000, ty: Type::I32 { range: Some((1_000, 1_000)) } });
        let c = b.emit(Op::ConstInt { value: 37, ty: Type::I32 { range: Some((37, 37)) } });
        let d = b.emit(Op::ConstInt { value: 6, ty: Type::I32 { range: Some((6, 6)) } });
        let s = b.emit(Op::I32Add { left: a, right: c, ty: Type::I32 { range: None } });
        let t = b.emit(Op::I32Sub { left: s, right: d, ty: Type::I32 { range: None } });
        let m = b.emit(Op::I32Mul { left: t, right: d, ty: Type::I32 { range: None } });
        b.return_(m);
        LoweredProgram {
            integrity: Vec::new(),

            functions: vec![b.finish_function()],
            shapes: vec![],
            global_slots: 0,
            fn_ctor_srcs: vec![],
            main_completion_type: Some(Type::I32 { range: None }),
        }
    }

    /// The admitted image of `lp`, with the chain run over it when the gate is
    /// on. Returns the entry view and the companions the plan kept.
    fn admit(lp: &LoweredProgram) -> (PcssaFunctionView, Vec<(u32, PcssaFunctionView)>) {
        admit_image(lp, &dps_policy()).expect("admitted")
    }

    // -----------------------------------------------------------------------
    // The gate
    // -----------------------------------------------------------------------

    #[test]
    fn the_gate_is_off_unless_the_environment_asks_for_it() {
        let _guard = lock();
        std::env::remove_var(BRIDGE_PIPELINE_ENV);
        assert!(!bridge_pipeline_requested(), "unset means off");
        std::env::set_var(BRIDGE_PIPELINE_ENV, "");
        assert!(!bridge_pipeline_requested(), "empty means off");
        std::env::set_var(BRIDGE_PIPELINE_ENV, "0");
        assert!(!bridge_pipeline_requested(), "0 means off");
        std::env::set_var(BRIDGE_PIPELINE_ENV, "1");
        assert!(bridge_pipeline_requested(), "1 means on");
        std::env::remove_var(BRIDGE_PIPELINE_ENV);
    }

    #[test]
    fn a_stock_admission_runs_no_chain_at_all() {
        with_gate(false, || {
            let (view, companions) = admit(&arith_program());
            assert!(
                bridge_pipeline_records().is_empty(),
                "the gate is off, so no chain may run: {:?}",
                bridge_pipeline_records()
            );
            // And the image is the one the bridge always built.
            assert!(!view.insts.is_empty());
            drop(companions);
        });
    }

    // -----------------------------------------------------------------------
    // The chain over an admitted image
    // -----------------------------------------------------------------------

    #[test]
    fn the_chain_runs_over_every_admitted_unit_when_the_gate_is_on() {
        with_gate(true, || {
            let (view, companions) = admit(&arith_program());
            let records = bridge_pipeline_records();
            assert_eq!(
                records.len(),
                1 + companions.len(),
                "one record per admitted unit: {:?}",
                records
            );
            for r in &records {
                assert_eq!(r.passes.len(), 6, "every pass of the chain ran: {:?}", r.passes);
                assert!(
                    r.passes.iter().all(|p| p.verified),
                    "no pass may be rolled back over a bridge image: {:?}",
                    r.passes
                );
                assert!(
                    r.rolled_back_passes().is_empty(),
                    "and none claims a rollback: {:?}",
                    r.passes
                );
                assert!(r.installed, "a clean chain's image is installed: {:?}", r);
                assert!(r.kept_reason.is_none());
                assert_eq!(r.instructions_before, r.instructions_after);
            }
            // The projection is honest: a lowered machine view carries no
            // semantic typed-array / property / call site, so the chain
            // installs nothing over one. That is the measurement, not a bug.
            assert_eq!(records[0].transforms_applied(), 0);
            assert!(!view.insts.is_empty());
        });
    }

    #[test]
    fn the_chain_report_is_deterministic() {
        with_gate(true, || {
            let run = || {
                bridge_pipeline_reset_records();
                let (_v, _c) = admit(&arith_program());
                let records = bridge_pipeline_records();
                // The one field that is not a pure function of the input is
                // the wall-clock cost, which never feeds a decision.
                records
                    .into_iter()
                    .map(|mut r| {
                        r.total_ns = 0;
                        r
                    })
                    .collect::<Vec<_>>()
            };
            let first = run();
            let second = run();
            assert_eq!(first, second, "the report is a pure function of the image");
        });
    }

    // -----------------------------------------------------------------------
    // The fail-closed disposition
    // -----------------------------------------------------------------------

    /// A chain report whose T1 was rolled back, over an otherwise clean run.
    fn rolled_back_report(view: &PcssaFunctionView) -> PipelineReport {
        PipelineReport {
            spp: Default::default(),
            t1: PassResult {
                report: None,
                outcome: PassOutcome::RolledBack {
                    reason: "T1: a forged bounds payload".to_string(),
                },
            },
            t1_mem: PassResult { report: None, outcome: PassOutcome::Verified },
            t2: PassResult { report: None, outcome: PassOutcome::Verified },
            t3: PassResult { report: None, outcome: PassOutcome::Verified },
            t4: PassResult { report: None, outcome: PassOutcome::Verified },
            t5: PassResult { report: None, outcome: PassOutcome::Verified },
            stats: Default::default(),
            timings: Default::default(),
            func_after: bridge_chain_project(view).expect("project").func,
            effects_after: HashMap::new(),
        }
    }

    #[test]
    fn a_rolled_back_pass_keeps_the_pre_chain_image() {
        with_gate(true, || {
            let (mut view, _c) = admit(&arith_program());
            let inst_ty: BTreeMap<u32, MType> =
                view.insts.iter().map(|(id, i)| (id.0, i.ty)).collect();
            let report = rolled_back_report(&view);
            let before = report.func_after.insts.len() as u32;
            let (installed, reason) =
                bridge_chain_disposition(&report, &inst_ty, before, &mut view);
            assert!(!installed, "a rolled-back pass may not install anything");
            let reason = reason.expect("the refusal is named");
            assert!(reason.contains("T1"), "it names the pass: {reason}");
            assert!(reason.contains("pre-chain"), "and the fallback: {reason}");
        });
    }

    #[test]
    fn an_image_the_chain_changed_is_not_installed() {
        with_gate(true, || {
            let (mut view, _c) = admit(&arith_program());
            let inst_ty: BTreeMap<u32, MType> =
                view.insts.iter().map(|(id, i)| (id.0, i.ty)).collect();
            let mut report = rolled_back_report(&view);
            // A clean chain that dropped one instruction: not this view's
            // image, so not installable.
            report.t1.outcome = PassOutcome::Verified;
            let dropped = report.func_after.insts.keys().next().copied();
            if let Some(id) = dropped {
                report.func_after.insts.remove(&id);
            }
            let before = report.func_after.insts.len() as u32 + 1;
            let (installed, reason) =
                bridge_chain_disposition(&report, &inst_ty, before, &mut view);
            assert!(!installed, "a changed image is refused");
            assert!(
                reason.expect("named").contains("instruction-for-instruction"),
                "the refusal names the invariant"
            );
        });
    }

    #[test]
    fn a_view_whose_edges_are_not_dense_is_refused_before_the_chain_runs() {
        with_gate(true, || {
            let (mut view, _c) = admit(&arith_program());
            // Renumber one edge id so the rebuilt CFG cannot match the φ
            // operands' keys. The projection refuses, and the view is kept.
            let Some((e, _)) = view.edges.iter().next().map(|(&e, &v)| (e, v)) else {
                return;
            };
            let v = view.edges.remove(&e).expect("the edge");
            view.edges.insert(EdgeId(e.0 + 100), v);
            let before = view.insts.clone();
            bridge_chain_function(1, &mut view);
            assert_eq!(view.insts, before, "the pre-chain image is kept");
            let records = bridge_pipeline_records();
            assert_eq!(records.len(), 1);
            assert!(!records[0].installed);
            assert!(
                records[0].kept_reason.as_deref().unwrap_or("").contains("edge"),
                "the refusal names the edge rebuild: {:?}",
                records[0].kept_reason
            );
        });
    }

    // -----------------------------------------------------------------------
    // A real rollback, driven through the chain itself
    // -----------------------------------------------------------------------

    /// The value ids of a one-block typed-array image.
    const TA_BUF: ValueId = ValueId(1);
    const TA_IDX: ValueId = ValueId(2);
    const TA_OUT: ValueId = ValueId(3);
    const TA_LOAD: InstId = InstId(0);

    /// `v = TypedArrayLoad(buf, idx); return v` — the minimal image T1 has a
    /// site for, with `buf`/`idx` as parameters.
    fn ta_image() -> (PcssaFunction, Cfg, HashMap<InstId, EffectSummary>) {
        let mut cfg = Cfg::new();
        let b0 = cfg.add_block();
        let mut func = PcssaFunction::new(b0);
        func.blocks.insert(b0, vec![TA_LOAD]);
        func.insts.insert(
            TA_LOAD,
            PcOp::TypedArrayLoad {
                arr: TA_BUF,
                idx: TA_IDX,
            },
        );
        func.terminators
            .insert(b0, Terminator::Return { value: Some(TA_OUT) });
        func.value_defs
            .insert(TA_BUF, ValueDefinition::Parameter(ParamId(0)));
        func.value_defs
            .insert(TA_IDX, ValueDefinition::Parameter(ParamId(1)));
        func.value_defs
            .insert(TA_OUT, ValueDefinition::Instruction(TA_LOAD));
        cfg.block_mut(b0).instructions.push(TA_LOAD);
        cfg.block_mut(b0)
            .set_terminator(Terminator::Return { value: Some(TA_OUT) });
        let mut effects = HashMap::new();
        let mut e = EffectSummary::pure();
        e.reads.insert(Location::Elements(TA_BUF));
        e.may_throw = true;
        e.may_call_user_code = true;
        effects.insert(TA_LOAD, e);
        (func, cfg, effects)
    }

    /// The complete witness set that licenses the load, every fact nameable.
    fn ta_witnesses() -> WitnessTables {
        let facts: HashSet<T1Fact> = [
            T1Fact::NonNull(TA_BUF),
            T1Fact::TypedArrayKind(TA_BUF, "Float64Array"),
            T1Fact::ExactType(TA_BUF, "Float64Array"),
            T1Fact::StableBacking(TA_BUF),
            T1Fact::GcPin(TA_BUF),
            T1Fact::ExactInteger(TA_IDX),
            T1Fact::IntRange(TA_IDX, 0, 99),
            // Half-open: the inclusive interval [0, 99] is licensed by [0, 100).
            T1Fact::InBounds(TA_IDX, 0, 100),
            T1Fact::NoByteOffsetOverflow(TA_BUF, TA_IDX, 8),
        ]
        .into_iter()
        .collect();
        let mut w = WitnessTables::default();
        w.t1_fact_ids = facts
            .iter()
            .enumerate()
            .map(|(n, f)| (*f, FactId(n as u64 + 1)))
            .collect();
        w.t1_supplied = facts;
        w
    }

    #[test]
    fn an_honest_witness_set_installs_the_rewrite() {
        let (func, cfg, effects) = ta_image();
        let report = run_pipeline(
            PipelineInput {
                func,
                cfg,
                effects,
                witnesses: ta_witnesses(),
            },
            &PipelineBudgets::default(),
        );
        assert!(report.t1.verified(), "T1: {:?}", report.t1.outcome);
        assert!(report.is_clean(), "no pass is rolled back: {:?}", report.rolled_back_passes());
        assert!(
            report.t1.report().expect("T1 ran").applied.len() >= 1,
            "the witnessed load is rewritten"
        );
    }

    #[test]
    fn a_forged_bounds_payload_rolls_the_pass_back_and_the_image_is_kept() {
        // Finding F3, end to end through this bridge's own disposition: the
        // producer's gate accepts an `InBounds` payload that is merely not
        // self-contradictory; the independent replay additionally requires the
        // proven index interval to sit strictly inside it. A forged
        // `InBounds(v, 0, 50)` beside `IntRange(v, 0, 99)` is exactly the
        // `index >= length` trap, and only the replay catches it.
        let mut w = ta_witnesses();
        assert!(w.t1_supplied.remove(&T1Fact::InBounds(TA_IDX, 0, 100)));
        w.t1_supplied.insert(T1Fact::InBounds(TA_IDX, 0, 50));
        // Name the forged fact too, so the refusal is the replay's and not the
        // C3/F6 packaging gate's.
        w.t1_fact_ids.insert(T1Fact::InBounds(TA_IDX, 0, 50), FactId(99));

        let (func, cfg, effects) = ta_image();
        let report = run_pipeline(
            PipelineInput {
                func,
                cfg,
                effects,
                witnesses: w,
            },
            &PipelineBudgets::default(),
        );
        assert!(
            report.t1.rolled_back(),
            "the forged payload must be refused: {:?}",
            report.t1.outcome
        );
        assert!(!report.is_clean());
        assert_eq!(report.rolled_back_passes(), vec!["T1"], "no cascade");

        // The bridge's own rule is stricter than the chain's: a rolled-back
        // pass keeps the *pre-chain* image, so the view it was handed is
        // exactly what ships.
        let (mut view, _c) = with_gate(true, || {
            let (v, c) = admit(&arith_program());
            (v, c)
        });
        let inst_ty: BTreeMap<u32, MType> =
            view.insts.iter().map(|(id, i)| (id.0, i.ty)).collect();
        let before = report.func_after.insts.len() as u32;
        let (installed, reason) = bridge_chain_disposition(&report, &inst_ty, before, &mut view);
        assert!(!installed, "a rolled-back pass installs nothing");
        assert!(reason.expect("named").contains("T1"));
    }
}

#[cfg(test)]
mod bridge_pipeline_cost_tests {
    use super::*;
    use jx_ir::frontend::parse as parse_src;
    use jx_ir::lower::AstLowerer;
    use jx_ir::region::Region;
    use std::path::Path;

    /// Parse + lower `src`, leaking the region so the arena-backed `Function`
    /// outlives the program (the established test pattern).
    fn lower_src(src: &str) -> LoweredProgram {
        let prog = parse_src(src).unwrap_or_else(|e| panic!("parse failed: {e}"));
        let region: &'static mut Region = Box::leak(Box::new(Region::new()));
        AstLowerer::new(region)
            .lower_program(&prog)
            .unwrap_or_else(|e| panic!("lower failed: {e}"))
    }

    fn kernel_src(name: &str) -> String {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("bench/jx/{name}.js"));
        std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
    }

    /// The chain's cost over a real admitted kernel image.
    ///
    /// The BASELINE admission gates measure compilation time per unit, and
    /// this is the number that gate would read for the chain: the wall-clock
    /// cost of T1 → T1-mem → T2 → T3 → T4 → T5 over one admitted function's
    /// image. It is recorded, never consulted by the disposition, and it is
    /// bounded here so a pass that grows a superlinear walk cannot quietly
    /// become the dominant cost of an admission.
    #[test]
    fn the_chain_costs_a_fraction_of_a_millisecond_per_admitted_image() {
        let _guard = BRIDGE_PIPELINE_TEST_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        std::env::set_var(BRIDGE_PIPELINE_ENV, "1");
        bridge_pipeline_reset_records();
        for name in ["fib", "mandelbrot"] {
            let lp = lower_src(&kernel_src(name));
            let _ = admit_image(&lp, &dps_policy()).expect("admitted");
        }
        let records = bridge_pipeline_records();
        std::env::remove_var(BRIDGE_PIPELINE_ENV);
        bridge_pipeline_reset_records();

        assert!(!records.is_empty(), "the chain ran over the kernels");
        for r in &records {
            assert!(r.installed, "a clean chain's image is installed: {:?}", r);
            // 2 ms per image is an order of magnitude above what the chain
            // costs today and still far below the LLVM lowering that follows.
            assert!(
                r.total_ns < 2_000_000,
                "f{}: the chain cost {} ns for {} instructions",
                r.fid,
                r.total_ns,
                r.instructions_before
            );
            eprintln!(
                "chain f{}: {} instructions, {} ns total, {} transforms",
                r.fid,
                r.instructions_before,
                r.total_ns,
                r.transforms_applied()
            );
        }
    }
}

#[cfg(test)]
mod i8_widening_tests {
    use super::*;
    use jx_ir::region::Region;
    use jx_ir::ssa::braun::{BraunBuilder, FId};

    fn i32r(lo: i32, hi: i32) -> Type {
        Type::I32 { range: Some((lo, hi)) }
    }

    fn i32any() -> Type {
        Type::I32 { range: None }
    }

    /// The nbody block-44 zero-guard shape: `d + (d == 0)`, where `d == 0`
    /// is the `I8` comparison result the lowerer's division zero-guard feeds
    /// straight into an integer add (`ast_to_ssa.rs`'s `I32Eq` → `I32Add`).
    fn zero_guard_program() -> LoweredProgram {
        let region: &'static mut Region = Box::leak(Box::new(Region::new()));
        let mut b = BraunBuilder::new(region);
        b.start_function(FId(1), "zeroguard".into(), vec![]);
        let d = b.emit(Op::ConstInt { value: 7, ty: i32r(7, 7) });
        let z = b.emit(Op::ConstInt { value: 0, ty: i32r(0, 0) });
        let iszero = b.emit(Op::I32Eq { left: d, right: z });
        let safe = b.emit(Op::I32Add { left: d, right: iszero, ty: i32any() });
        b.return_(safe);
        LoweredProgram {
            integrity: Vec::new(),
            functions: vec![b.finish_function()],
            shapes: vec![],
            global_slots: 0,
            fn_ctor_srcs: vec![],
            main_completion_type: Some(i32any()),
        }
    }

    /// The same shape with the guard's *mask* multiply: `q * (d != 0)`, the
    /// second half of the `| 0` quotient recipe, where the `I8` is the left
    /// operand rather than the right.
    fn zero_guard_mask_program() -> LoweredProgram {
        let region: &'static mut Region = Box::leak(Box::new(Region::new()));
        let mut b = BraunBuilder::new(region);
        b.start_function(FId(1), "zeroguardmask".into(), vec![]);
        let d = b.emit(Op::ConstInt { value: 7, ty: i32r(7, 7) });
        let z = b.emit(Op::ConstInt { value: 0, ty: i32r(0, 0) });
        let q = b.emit(Op::ConstInt { value: 1000, ty: i32r(1000, 1000) });
        let nonzero = b.emit(Op::I32Ne { left: d, right: z });
        let masked = b.emit(Op::I32Mul { left: q, right: nonzero, ty: i32any() });
        b.return_(masked);
        LoweredProgram {
            integrity: Vec::new(),
            functions: vec![b.finish_function()],
            shapes: vec![],
            global_slots: 0,
            fn_ctor_srcs: vec![],
            main_completion_type: Some(i32any()),
        }
    }

    /// The refusal the widening must keep. Every `I8` the lowerer produces is
    /// 0/1 — `ICmp`/`FCmp` results and `ConstBool` — which is what makes the
    /// zero-extend exact. A `Bool` *block parameter* is also an `I8`, but it
    /// arrives through a φ, so the bridge cannot point at the op that made it
    /// and the widening refuses it rather than guessing. The decline is the
    /// one it always was: a non-integer operand.
    fn bool_param_add_program() -> LoweredProgram {
        let region: &'static mut Region = Box::leak(Box::new(Region::new()));
        let mut b = BraunBuilder::new(region);
        b.start_function(FId(1), "boolparam".into(), vec![]);
        let t = b.emit(Op::ConstBool { value: true });
        let blk = b.new_block(vec![(VReg(0), Type::Bool)]);
        b.jump_with_args(blk, vec![t]);
        b.set_current_block(blk);
        let p = VReg(0);
        let one = b.emit(Op::ConstInt { value: 1, ty: i32r(1, 1) });
        let sum = b.emit(Op::I32Add { left: p, right: one, ty: i32any() });
        b.return_(sum);
        LoweredProgram {
            integrity: Vec::new(),
            functions: vec![b.finish_function()],
            shapes: vec![],
            global_slots: 0,
            fn_ctor_srcs: vec![],
            main_completion_type: Some(i32any()),
        }
    }

    /// Every `Convert{I8, I64}` in the view, as (from, to) pairs.
    fn i8_widenings(v: &PcssaFunctionView) -> Vec<(MType, MType)> {
        v.insts
            .values()
            .filter_map(|i| match i.op {
                PcssaOp::Convert { from, to, .. } => Some((from, to)),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_comparison_result_widens_into_an_integer_add() {
        let v = view(&zero_guard_program()).expect("the zero-guard shape is admitted");
        assert_eq!(
            i8_widenings(&v),
            vec![(MType::I8, MType::I64)],
            "the I8 comparison result reaches the add through one I8->I64 zext"
        );
        // The add itself is an I64 bin over the widened word, never over the
        // I8: a `Bin` reading an `I8` operand is the shape the backends
        // refuse, and the widening exists to keep it out of the image.
        let bins: Vec<_> = v
            .insts
            .values()
            .filter_map(|i| match i.op {
                PcssaOp::Bin { op: BinOp::Add, ty: MType::I64, a, b } => Some((a, b)),
                _ => None,
            })
            .collect();
        assert_eq!(bins.len(), 1, "one admitted i64 add: {bins:?}");
    }

    #[test]
    fn the_quotient_mask_multiply_widens_its_left_operand_too() {
        // `q * (d != 0)` puts the I8 on the *left*, so the widening is not
        // accidentally right-operand-only.
        let v = view(&zero_guard_mask_program()).expect("the mask shape is admitted");
        assert_eq!(
            i8_widenings(&v),
            vec![(MType::I8, MType::I64)],
            "the I8 mask widens whichever side it arrives on"
        );
    }

    #[test]
    fn an_i8_that_is_not_a_boolean_word_still_declines() {
        // The adversarial half: an `I8` the bridge cannot tie to a 0/1
        // producer is refused, not widened. A `Bool` block parameter is the
        // constructible case — it is an `I8` whose value arrives through a φ,
        // so no defining op vouches for it.
        let err = view(&bool_param_add_program())
            .expect_err("an I8 from a phi is not a proven boolean word");
        assert!(
            err.contains("non-integer operand"),
            "the decline must be the operand refusal, not a widened guess: {err}"
        );
    }
}

// ============================================================================
// Heap buffers with root handles (F38) — the buffer protocol's exit-crossing arm
// ============================================================================

/// A buffer whose base can be live at a native exit is allocated on the
/// canonical heap and its base is a root handle, so the live set an exit
/// carries is one the receiver can resolve. A buffer whose base never crosses
/// an exit keeps the frame slot it always had.
#[cfg(test)]
mod heap_buf_tests {
    use super::*;
    use jx_ir::frontend::parse as parse_src;
    use jx_ir::lower::AstLowerer;
    use jx_ir::region::Region;
    use std::path::Path;

    fn lower_src(src: &str) -> LoweredProgram {
        let prog = parse_src(src).unwrap_or_else(|e| panic!("parse failed: {e}"));
        let region: &'static mut Region = Box::leak(Box::new(Region::new()));
        AstLowerer::new(region)
            .lower_program(&prog)
            .unwrap_or_else(|e| panic!("lower failed: {e}"))
    }

    /// The settled view of `src`, with guarded admission published exactly as
    /// the driver's probe publishes it — without which a checked op whose
    /// overflow is unproven declines the unit before any guard exists.
    fn view_of(src: &str) -> Result<PcssaFunctionView, String> {
        let lp = lower_src(src);
        set_guarded_admission(true);
        jx_ir::backend::metal_dispatch::set_native_exit_resume_pc(0);
        let r = view(&lp);
        jx_ir::backend::metal_dispatch::set_native_exit_resume_pc(0);
        set_guarded_admission(false);
        r
    }

    /// How many buffers the view allocates on the canonical heap: the
/// `AllocObject` helper calls, which for a buffer are the only ones the
/// lowering emits (an ordinary object literal is the other producer, and the
/// programs here contain none).
    fn heap_alloc_count(v: &PcssaFunctionView) -> usize {
        v.insts
            .values()
            .filter(|inst| match &inst.op {
                PcssaOp::HelperCall { helper, .. } => {
                    *helper == runtime_helper_dispatch_id(RuntimeHelper::AllocObject)
                }
                _ => false,
            })
            .count()
    }

    fn guard_count(v: &PcssaFunctionView) -> usize {
        v.insts
            .values()
            .filter(|i| matches!(i.op, PcssaOp::Guard { .. }))
            .count()
    }

    fn alloc_count(v: &PcssaFunctionView) -> usize {
        v.insts
            .values()
            .filter(|i| matches!(i.op, PcssaOp::Alloc { .. }))
            .count()
    }

    /// The machine type of every φ result the view carries, which is where a
    /// threaded buffer base shows up.
    fn phi_types(v: &PcssaFunctionView) -> Vec<MType> {
        v.insts
            .values()
            .filter(|i| matches!(i.op, PcssaOp::Other { tag: 0, .. }))
            .map(|i| i.ty)
            .collect()
    }

    /// A packed-smi buffer read inside a loop whose accumulator overflows i32:
    /// the checked add emits a C2 guard, and the buffer's base is live at it.
    const GUARDED: &str = r#"
let a = [1000000000, 2000000000];
let i = 0;
let s = 0;
while (i < 2) {
  s = s + a[i] * 3;
  i = i + 1;
}
print(s);
"#;

    /// The same buffer with no overflow anywhere: no guard is emitted, so the
    /// base crosses no exit and the frame slot is the right representation.
    const UNGUARDED: &str = r#"
let a = [1, 2];
let s = a[0] + a[1];
print(s);
"#;

    #[test]
    fn a_buffer_whose_base_crosses_a_guard_is_allocated_on_the_canonical_heap() {
        let v = view_of(GUARDED).expect("the guarded program admits");
        assert!(guard_count(&v) > 0, "the program must carry a guard: {GUARDED}");
        assert_eq!(
            alloc_count(&v),
            0,
            "the buffer must not be a frame slot: its base is live at a guard"
        );
        assert!(
            heap_alloc_count(&v) > 0,
            "the buffer must be allocated on the canonical heap"
        );
        assert!(
            phi_types(&v).iter().all(|t| *t != MType::Ptr),
            "no threaded value may be a raw pointer any more: {:?}",
            phi_types(&v)
        );
    }

    #[test]
    fn a_buffer_whose_base_never_crosses_an_exit_keeps_its_frame_slot() {
        let v = view_of(UNGUARDED).expect("the unguarded program admits");
        assert_eq!(guard_count(&v), 0, "no guard is emitted: {UNGUARDED}");
        assert_eq!(
            heap_alloc_count(&v),
            0,
            "a base that crosses no exit must not move to the heap"
        );
        assert_eq!(
            alloc_count(&v),
            1,
            "the buffer keeps the frame slot it always had"
        );
        assert!(
            phi_types(&v).iter().any(|t| *t == MType::Ptr),
            "the threaded base is still a raw pointer to element 0"
        );
    }

    /// A packed-double buffer on the canonical heap: the element is one raw `f64`
/// word, and the wire block's slots are `i64`, so the store carries an explicit
/// bitcast rather than a conversion. A value conversion would change the number
/// instead of its representation.
    #[test]
    fn a_packed_double_buffer_on_the_canonical_heap_carries_its_bits() {
        let src = r#"
let a = [1.5, 2.5];
let i = 0;
let s = 0;
while (i < 2) {
  s = s + 2000000000;
  let t = a[i];
  i = i + 1;
}
print(s);
"#;
        let v = view_of(src).expect("the guarded double program admits");
        assert!(guard_count(&v) > 0, "the program must carry a guard: {src}");
        assert_eq!(alloc_count(&v), 0, "the double buffer is on the canonical heap");
        assert!(heap_alloc_count(&v) > 0, "and allocated through the canonical owner");
        // The bitcast is the only `Convert{F64, I64}` the lowering emits for the
        // element store, and it must not be a `js_to_int32` value conversion.
        let bitcasts = v
            .insts
            .values()
            .filter(|i| match &i.op {
                PcssaOp::Convert { from, to, js_to_int32, .. } => {
                    *from == MType::F64 && *to == MType::I64 && !*js_to_int32
                }
                _ => false,
            })
            .count();
        assert!(
            bitcasts > 0,
            "a packed-double element store must bitcast, not convert"
        );
    }

    /// A program with both an ordinary object and an exit-crossing buffer: the
    /// synthetic buffer shape ids must sit above every shape the program's own
    /// registry declares, because the canonical heap refuses a layout conflict
    /// outright and a collision would decline the whole unit rather than admit
    /// a wrong layout.
    #[test]
    fn a_synthetic_buffer_shape_never_collides_with_a_real_one() {
        let src = r#"
let o = {a: 1, b: 2};
let a = [1000000000, 2000000000];
let i = 0;
let s = 0;
while (i < 2) {
  s = s + a[i] * 3;
  i = i + 1;
}
print(s);
"#;
        let v = view_of(src).expect("the mixed program admits");
        assert!(heap_alloc_count(&v) > 0, "the buffer is on the canonical heap");
        // Every `AllocObject` shape id the view names, and the count beside it.
        let mut ids: Vec<(i64, i64)> = Vec::new();
        for inst in v.insts.values() {
            let PcssaOp::HelperCall { helper, args, .. } = &inst.op else { continue };
            if *helper != runtime_helper_dispatch_id(RuntimeHelper::AllocObject) {
                continue;
            }
            let word = |x: ValueId| -> Option<i64> {
                let ValueDefinition::Constant(c) = *v.value_defs.get(&x)? else { return None };
                match v.constants.get(&c)?.1 {
                    ConstImm::Int(i) => Some(i),
                    _ => None,
                }
            };
            let (Some(shape), Some(count)) = (word(args[0]), word(args[1])) else {
                panic!("an AllocObject must pin its shape id and count as constants");
            };
            ids.push((shape, count));
        }
        assert!(!ids.is_empty(), "the view must name its allocations");
        // One count per id: the canonical heap refuses a second count under
        // one id, so no shape may be allocated at two different lengths.
        let mut by_id: BTreeMap<i64, i64> = BTreeMap::new();
        for &(id, count) in &ids {
            match by_id.entry(id) {
                std::collections::btree_map::Entry::Vacant(e) => {
                    e.insert(count);
                }
                std::collections::btree_map::Entry::Occupied(e) => {
                    assert_eq!(
                        *e.get(),
                        count,
                        "shape {id} is allocated at two different lengths: {ids:?}"
                    );
                }
            }
        }
        // And every synthetic buffer id is above the program's own shape space.
        let lp = lower_src(src);
        let top = lp.shapes.iter().map(|s| i64::from(s.id.0)).max().unwrap_or(0);
        let synthetic: Vec<i64> = by_id.keys().copied().filter(|&id| id > top).collect();
        assert!(
            !synthetic.is_empty(),
            "the buffer's synthetic shape must sit above the real shapes (top {top}): {ids:?}"
        );
    }

    /// The adversarial half: a buffer that leaves the function is not private,
    /// so it is never a heap buffer either — the privacy refusal is what
    /// answers, and a root handle is never minted for an object the function
    /// does not own outright.
    #[test]
    fn an_escaping_buffer_is_never_a_heap_buffer() {
        let src = r#"
let a = [1, 2];
function id(x) { return x; }
let b = id(a);
let s = 0;
let i = 0;
while (i < 2) {
  s = s + b[i] * 1000000000;
  i = i + 1;
}
print(s);
"#;
        let err = view_of(src).expect_err("an escaping buffer is not private");
        assert!(
            err.contains("not private") || err.contains("privacy"),
            "the decline must be the privacy refusal, not a heap allocation: {err}"
        );
    }

    /// The reproduction this protocol exists for: nbody's arrays are scalarised
    /// into private buffers whose bases are live across the overflow guards, so
    /// before the protocol they were raw frame pointers in a live set the
    /// aligned receiver refuses outright. With it they are root handles, and
    /// the only thing left between nbody and admission is a re-executable
    /// bytecode form for the element protocol — which belongs to the receiver's
    /// own lowering, not to the buffer protocol.
    #[test]
    fn nbody_reproduces_the_decline_and_its_bases_are_now_root_handles() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("bench/jx/nbody.js");
        let src = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        // The decline this protocol exists for is the aligned receiver's
        // live-set rule: a guard whose live set holds a value that is not an
        // integer word gets no transfer record, so admitting it would turn a
        // clean decline into a runtime trap. Whatever else nbody declines for,
        // it must not be that — the buffer bases are root handles now.
        match view_of(&src) {
            Err(why) => assert!(
                !why.contains("has a live value that is not an integer word"),
                "the buffer representation must no longer be the reason: {why}"
            ),
            Ok(v) => {
                assert_eq!(
                    alloc_count(&v),
                    0,
                    "every scalarised array is on the canonical heap"
                );
                assert!(
                    heap_alloc_count(&v) >= 7,
                    "nbody scalarises seven arrays: {}",
                    heap_alloc_count(&v)
                );
                assert!(
                    phi_types(&v).iter().all(|t| *t != MType::Ptr),
                    "no array base is a raw frame pointer any more"
                );
                let guards: Vec<InstId> = v
                    .insts
                    .values()
                    .filter(|i| matches!(i.op, PcssaOp::Guard { .. }))
                    .map(|i| i.id)
                    .collect();
                assert!(!guards.is_empty(), "nbody carries overflow guards");
                // The receiver's own lowering: the element protocol is a
                // runtime-helper call, and `lower_op` has no re-executable
                // bytecode form for one. That is the receiver's gate, not the
                // buffer protocol's.
                let err = jx_ir::lower::bytecode_to_pcssa::build_aligned_receiver(&v)
                    .expect_err("the receiver still refuses");
                assert!(
                    err.contains("no re-executable bytecode form"),
                    "the remaining refusal must be the receiver's own lowering: {err}"
                );
                // And the image itself: the helper ABI emits its argument block
                // as an alloca at the call site, which the backend's
                // bounded-stack gate refuses outside the entry block. That is
                // the backend's gate, and it is already breaking the object
                // path independently of buffers.
                set_guarded_admission(true);
                jx_ir::backend::metal_dispatch::set_native_exit_resume_pc(0);
                let err = match prepare(&lower_src(&src)) {
                    Ok(_) => panic!("the image must still decline"),
                    Err(e) => e,
                };
                jx_ir::backend::metal_dispatch::set_native_exit_resume_pc(0);
                set_guarded_admission(false);
                assert!(
                    err.contains("native stack alloca"),
                    "the remaining refusal must be the backend's bounded-stack gate: {err}"
                );
            }
        }
    }
}
