//! Fact producers over PC-SSA (BASELINE Phase 4 / FINAL.md §6).
//!
//! A *fact producer* walks a read-only PC-SSA function view
//! ([`crate::verify::PcssaFunction`], the `PcOp`-based image the per-family
//! witness checkers consume) and **establishes** the T1/T2 proof families
//! with a replayable witness attached to every claim. Admission today
//! declines many shapes for *lack of facts*; this module derives those facts
//! from the IR itself so the independent verifier has more established claims
//! to consume.
//!
//! # What is produced
//!
//! * **Op-semantic facts** — [`Fact::NonNull`], [`Fact::ValueType`],
//!   [`Fact::ExactInteger`], [`Fact::ShapeFact`], [`Fact::OwnDataProperty`],
//!   [`Fact::PrototypeFact`] — from the *defining op* of each value
//!   (allocation → non-null + object-typed + shaped + own-propertied;
//!   arithmetic → non-null + F64; length → non-null + I64 + exact-integer;
//!   comparison → non-null + Bool; ...).
//! * **Constant facts** — [`Fact::NonNull`], [`Fact::ValueType`],
//!   [`Fact::ExactInteger`], [`Fact::IntRange`], [`Fact::InBounds`] — from
//!   integer constants (constant propagation).
//! * **Loop-bound facts** — [`Fact::ExactInteger`], [`Fact::IntRange`],
//!   [`Fact::InBounds`] — from a conservative counted-loop analysis over the
//!   CFG: the induction variable's half-open `[init, init + trips * step)`
//!   extent, derived from the loop's **trip count** in `i128` arithmetic so
//!   every intermediate is overflow-checked before anything is narrowed to
//!   `i64`, imitating the landed `opt::tripcount` witness pattern.
//! * **Stable-backing facts** — [`Fact::StableBacking`] — for an array whose
//!   backing store the IR proves cannot detach, resize or free: no call, no
//!   store to that array, and (when the caller supplies them) no effect
//!   summary flagging re-entry, suspension or shared memory.
//! * **Call-target facts** — [`Fact::CallTarget`] — for a direct call site
//!   whose single callee the closed-world call graph
//!   ([`crate::ir::summary::t3::CallGraph`]) established, with a statically
//!   stable callee definition and no re-entering instruction in the function.
//! * **Typed-array bounds facts** — [`Fact::InBounds`] — for a typed-array
//!   index whose proven interval lies inside the receiver's *proven* length.
//!   The length comes from the allocation (or a φ whose operands agree on
//!   it); it is never invented, and an index that can reach the length gets
//!   no fact.
//! * **Deeper prototype chains** — [`Fact::PrototypeFact`] — the registered
//!   chain extended through the per-shape chains the model carries, withheld
//!   when an instruction in the function can mutate a prototype.
//! * **Realm-stable shape identity** — [`ShapeContentHash`] — published
//!   *beside* every `ShapeFact` / `PrototypeFact` the producer emits, derived
//!   from the shape's **content** (field names, field types, and its
//!   prototype's identity, recursively) rather than from the process-local
//!   [`ShapeId`] the grammar payload must keep carrying for in-process use.
//!
//! # Realm stability / finding F6
//!
//! A [`ShapeId`] is a process-local registry index: two processes that build
//! the same shape can hand out different ids, so a fact payload that carries
//! only the id is not comparable across realms, packages or cache entries
//! (F6/C3). The producer therefore publishes a second, *content-derived*
//! identity for every shape fact it emits — [`RealmStableIdentities`] — and
//! the independent checker re-derives that identity from the [`ObjectModel`]
//! alone, never from the recorded digest (F3). Two models that register the
//! same content under different local ids produce byte-identical
//! [`RealmStableIdentities::canonical_bytes`], which is what makes a
//! serialized fact comparable across processes; no local id ever enters those
//! bytes.
//!
//! # Soundness / finding F3
//!
//! Every produced fact carries a [`FactWitness`]. The independent checker
//! (`tests/verify/facts.rs`) re-derives the claim from the witness — and, for
//! the op-semantic and constant families, from the IR itself through the
//! landed per-family [`crate::ir::facts::witness::check_fact`]. A **valid fact
//! is not automatically a valid rewrite** (F3): the producer never emits a
//! claim it cannot re-derive, and an unprovable fact is *absent*, never
//! assumed.
//!
//! The loop-bound families carry a richer witness than the landed per-family
//! checkers model today (those witness only constant ranges — a φ-defined
//! induction variable is `NotWitnessed` there, fail closed). The checker
//! therefore replays the loop evidence arithmetically *and* re-grounds it in
//! the IR, mirroring `opt::tripcount`, whose facts likewise are not routed
//! through the per-family checkers.
//!
//! The shape / own-property / prototype-chain payloads are sourced from an
//! [`ObjectModel`] — the same shape-registry knowledge the T2 admission path
//! (`llvm_entry`) consumes. An object with no registered shape produces **no**
//! `ShapeFact` (fail closed); the witness confirms only object-ness, exactly
//! as the landed `check_shape_fact` does.

use crate::ir::facts::grammar::{Fact, FactId, FuncId, ShapeIntegrity};
use crate::ir::pcssa::block::Terminator;
use crate::ir::pcssa::effects::{EffectSummary, PropertyKey};
use crate::ir::pcssa::ids::{BlockId, InstId, ValueId};
use crate::ir::pcssa::ops::{PcConst, PcOp};
use crate::ir::types::{ElemKind, Type};
use crate::ssa::braun::ShapeId;
use crate::verify::PcssaFunction;
use blake3::Hasher;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Deepest prototype chain the producer will publish. The walk is cycle-safe
/// on its own (a shape already in the chain is never repeated); the cap bounds
/// the published payload regardless.
const MAX_PROTO_HOPS: usize = 32;

/// Domain-separation tag for a single shape's realm-stable content identity.
/// Changing it changes every digest, so an artifact built by one tag is never
/// mistaken for one built by another.
const SHAPE_CONTENT_TAG: &[u8] = b"jx-shape-content-v1";

/// Domain-separation tag for a prototype chain's realm-stable identity.
const PROTO_CHAIN_CONTENT_TAG: &[u8] = b"jx-proto-chain-content-v1";

/// Domain-separation tag for the integrity half of a shape's realm-stable
/// identity. Only ever mixed in for a **non-default** (restricted) state, so
/// an extensible shape's identity is exactly its content digest and a
/// restricted one is a digest no extensible shape of the same layout can
/// produce.
const SHAPE_INTEGRITY_TAG: &[u8] = b"jx-shape-integrity-v1";

/// Domain-separation tag for the canonical serialization of the identities
/// published beside a function's shape facts.
const REALM_IDENTITY_TAG: &[u8] = b"jx-realm-identity-v1";

/// One established fact together with its replayable witness.
#[derive(Debug, Clone, PartialEq)]
pub struct ProducedFact {
    /// Stable id inside the proof package (monotonic, never reused).
    pub id: FactId,
    /// The grammar fact established by the producer.
    pub fact: Fact,
    /// The replayable evidence behind the claim.
    pub witness: FactWitness,
}

/// The replayable evidence behind a [`ProducedFact`].
///
/// The independent checker re-derives the fact's claim from the witness
/// alone — never trusting the recorded [`Fact`] payload (finding F3). For the
/// op-semantic and constant families the witness names the defining
/// instruction, so the checker re-reads the op from the IR; for the
/// loop-bound families the witness is self-contained arithmetic evidence
/// (init/step/bound) that the checker recomputes and re-grounds in the loop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FactWitness {
    /// Re-derive from the defining op at `inst`: object-ness, natural type,
    /// or integer-ness. Replay looks the op up in the IR and re-derives the
    /// property the fact claims.
    DefiningOp { inst: InstId },
    /// An integer constant at `inst`; replay checks the constant lies inside
    /// the fact's claim (range / bounds / integer-ness / non-null).
    Constant { inst: InstId, value: i64 },
    /// A counted-loop induction variable. Replay recomputes the interval from
    /// `init`/`step`/`bound`/`inclusive` — the trip count
    /// `ceil(span / |step|)`, the exit value `init + trips * step`, and the
    /// visited extent between them — and re-grounds it against the loop
    /// named by `header`/`iv` (mirrors `opt::tripcount::TripCountWitness`).
    ///
    /// The witness is self-contained arithmetic evidence, so it replays
    /// whichever representation the loop's φ arrives in: the registry form
    /// and the instruction form (`PcOp::Phi` in the header block) ground to
    /// the same `(init, step, bound, inclusive)`.
    LoopBound {
        header: BlockId,
        iv: ValueId,
        init: i64,
        step: i64,
        bound: i64,
        inclusive: bool,
    },
}

impl FactWitness {
    /// The inclusive `[lo, hi]` interval a loop-bound witness establishes for
    /// its induction variable, or `None` when the evidence is not a
    /// well-formed counted loop (zero step, a step that never meets the
    /// guard bound, or an extent that escapes `i64`).
    ///
    /// The interval covers every value the induction variable can hold at the
    /// loop header: the entry value `init` and each `init + k*step` for which
    /// the header guard still holds. It is derived from the loop's **trip
    /// count** rather than from the guard bound alone, so a non-unit step
    /// stays tight (`for (i = 0; i < 10; i += 3)` visits `0, 3, 6, 9` — a
    /// bound-derived interval would also admit `10`) and every intermediate
    /// is computed in `i128` and narrowed only once it is known to fit.
    pub fn loop_interval(&self) -> Option<(i64, i64)> {
        let FactWitness::LoopBound { init, step, bound, inclusive, .. } = self else {
            return None;
        };
        let extent = loop_extent(*init, *step, *bound, *inclusive)?;
        Some((extent.lo, extent.hi))
    }

    /// The half-open index interval `[lo, hi)` covering every value the
    /// induction variable holds at the header — the form a typed-array index
    /// needs, where `hi` is the first index the loop does not visit.
    ///
    /// For the canonical unit step this is exactly `[init, init + trips *
    /// step)`: the lower bound is the entry value and the upper bound the
    /// first value the guard rejects. A larger step visits only every
    /// `step`-th value, so the published interval is the tight one over the
    /// visited values — narrower, never wider, than the travel extent.
    ///
    /// `None` when the extent is not well-formed, when the interval can reach
    /// a negative index (the emitter traps on the unsigned
    /// `index >= length` compare), or when the upper bound escapes `u64`.
    pub fn loop_index_bounds(&self) -> Option<(u64, u64)> {
        let FactWitness::LoopBound { init, step, bound, inclusive, .. } = self else {
            return None;
        };
        loop_extent(*init, *step, *bound, *inclusive)?.half_open()
    }
}

/// The proven extent of one counted loop.
///
/// Every field comes from the loop's shape alone; the arithmetic runs in
/// `i128` so no intermediate can wrap, and the visited bounds are narrowed to
/// `i64` only after the extent is known to fit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LoopExtent {
    /// How many times the header guard holds, counting the entry value.
    /// Always `>= 1`: a guard that is already false at entry has no extent.
    trips: i128,
    /// The first value the guard rejects: `init + trips * step`.
    end: i128,
    /// The inclusive `[lo, hi]` of the values the IV holds at the header.
    lo: i64,
    hi: i64,
}

impl LoopExtent {
    /// The half-open index interval over the visited values.
    fn half_open(&self) -> Option<(u64, u64)> {
        if self.lo < 0 {
            return None; // the emitter traps on the unsigned compare
        }
        // `hi` is a visited value, so `hi + 1` is at most `i64::MAX + 1` —
        // representable, but checked rather than assumed.
        let hi = i128::from(self.hi).checked_add(1)?;
        let hi = u64::try_from(hi).ok()?;
        Some((self.lo as u64, hi))
    }
}

/// Derive the extent of the counted loop that `init`, `step`, `bound` and
/// `inclusive` describe, or `None` when it is not a well-formed terminating
/// counted loop.
///
/// The arithmetic mirrors `opt::tripcount::counted_trips` (read-only): the
/// same `ceil(span / |step|)` trip count over the same span. It is a mirror
/// rather than a call because that analysis is typed over the legacy SSA
/// (`Function`/`BId`/`VReg`) while this producer works over PC-SSA
/// `ValueId`/`BlockId`; the `i128` discipline here is the stricter one (no
/// saturation — an extent that would escape `i64` fails closed instead of
/// clamping to a bound the loop never visits).
///
/// `inclusive` is the guard's inclusivity — `iv < bound` is exclusive,
/// `iv <= bound` inclusive — and the step's sign gives the direction: a
/// positive step rises toward the bound, a negative one falls. A zero step,
/// a guard that is already false at entry (the body never runs, so the only
/// value the φ ever holds is the unvisited entry value, which the analysis
/// refuses to publish), and any extent that escapes `i64` all fail closed.
fn loop_extent(init: i64, step: i64, bound: i64, inclusive: bool) -> Option<LoopExtent> {
    if step == 0 {
        return None; // not a counted loop: it would not terminate
    }
    let (init, step, bound) = (i128::from(init), i128::from(step), i128::from(bound));
    let upward = step > 0;
    // The last value the guard accepts, and the span from `init` to it
    // (both ends included). An exclusive guard rejects the bound itself; an
    // inclusive one accepts it. All of this is `i128`, so a bound at the
    // `i64` edge cannot wrap the way a `bound - 1` in `i64` would — and every
    // step is `checked_`, so an extent that would escape `i128` (an
    // `i64::MIN`-to-`i64::MAX` span against a maximal step) fails closed
    // instead of wrapping.
    let (last_accepted, span) = if upward {
        let edge = if inclusive { bound } else { bound.checked_sub(1)? };
        (edge, edge.checked_sub(init)?.checked_add(1)?)
    } else {
        let edge = if inclusive { bound } else { bound.checked_add(1)? };
        (edge, init.checked_sub(edge)?.checked_add(1)?)
    };
    if span <= 0 {
        return None; // the guard is already false at entry
    }
    // trips = ceil(span / |step|): the first count whose next value is past
    // the last accepted one. Both operands are positive, so the ceiling is
    // exact. `span` is at most `2^64` and `|step|` at most `2^63`, so
    // `trips * step` stays far inside the `i128` range — checked anyway.
    let mag = step.abs();
    let trips = span / mag + i128::from(span % mag != 0);
    let end = init.checked_add(trips.checked_mul(step)?)?; // first rejected value
    let last = end.checked_sub(step)?; // the final value the header really sees
    // Soundness invariants, checked rather than assumed: the exit value is
    // past the last value the guard accepts, and the final visited value is
    // at or inside it.
    debug_assert!(if upward {
        end > last_accepted && last <= last_accepted
    } else {
        end < last_accepted && last >= last_accepted
    });
    // The visited values are `init + k*step` for `k` in `0..trips`; each
    // satisfies the guard, so each lies between `init` and `last_accepted`
    // and therefore inside `i64`. The narrowing is still checked.
    let (lo, hi) = if upward { (init, last) } else { (last, init) };
    let lo = i64::try_from(lo).ok()?;
    let hi = i64::try_from(hi).ok()?;
    Some(LoopExtent { trips, end, lo, hi })
}

// ---------------------------------------------------------------------------
// Realm-stable shape identity (F6/C3)
// ---------------------------------------------------------------------------

/// A shape's realm-stable identity: blake3 over its **content**.
///
/// The process-local [`ShapeId`] a [`Fact::ShapeFact`] payload carries is a
/// registry index, so it is only meaningful inside the process that built the
/// registry. This digest is derived from what the shape *is* — its field
/// names, its field types, and its prototype's identity — so two processes
/// that build the same shape derive the same 32 bytes regardless of which
/// local id each handed out. That is what lets a serialized fact be compared
/// across realms, packages and cache entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ShapeContentHash(pub [u8; 32]);

impl ShapeContentHash {
    /// The all-zero digest. Never a valid identity: it is what an unregistered
    /// shape would hash to if the fail-closed `None` were flattened, so it is
    /// reserved as an explicit "no identity" marker.
    pub const ZERO: Self = Self([0u8; 32]);

    /// Lowercase hex, for diagnostics and reports.
    pub fn to_hex(self) -> String {
        hex::encode(self.0)
    }

    /// Whether this is the reserved no-identity marker rather than a digest.
    pub fn is_zero(self) -> bool {
        self.0 == [0u8; 32]
    }
}

impl std::fmt::Display for ShapeContentHash {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.to_hex())
    }
}

/// The content a shape's realm-stable identity is derived from.
///
/// Registered per shape in [`ObjectModel`]. A shape with no registered
/// content has **no** realm-stable identity — the producer fails closed rather
/// than hashing a description it was not given.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ShapeContent {
    /// Field names in slot order.
    pub field_names: Vec<String>,
    /// Field types in slot order. Hashed independently of `field_names` (both
    /// lengths enter the digest), so a descriptor whose two vectors disagree
    /// in length still hashes unambiguously.
    pub field_types: Vec<Type>,
    /// The shape this shape's prototype is, when the registry knows it.
    /// `None` ends the walk.
    pub proto: Option<ShapeId>,
}

/// One shape's realm-stable identity published beside its process-local id.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShapeIdentity {
    /// The process-local registry id the grammar payload carries. Kept for
    /// in-process use only; it never enters a serialized identity.
    pub local: ShapeId,
    /// The content-derived, realm-stable identity.
    pub content: ShapeContentHash,
}

/// One prototype chain's realm-stable identity published beside its
/// process-local ids.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProtoChainIdentity {
    /// The process-local shape ids the grammar payload carries, root last.
    pub local: Vec<ShapeId>,
    /// The content-derived identity of the whole chain.
    pub content: ShapeContentHash,
}

/// The realm-stable identities published beside the shape / prototype facts a
/// producer run emitted.
///
/// This is the F6/C3 half of a shape fact: the grammar payload keeps the
/// process-local id the in-process consumers need, and this table supplies the
/// identity that survives a process boundary. It is keyed by value so a
/// consumer can go from a fact straight to its realm-stable identity through
/// [`RealmStableIdentities::for_fact`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RealmStableIdentities {
    /// value → the identity published beside its `ShapeFact`.
    pub shapes: BTreeMap<ValueId, ShapeIdentity>,
    /// value → the identity published beside its `PrototypeFact`.
    pub proto_chains: BTreeMap<ValueId, ProtoChainIdentity>,
}

/// Which family a realm-stable identity belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RealmStableIdentity<'a> {
    /// A `ShapeFact`'s identity.
    Shape(&'a ShapeIdentity),
    /// A `PrototypeFact`'s identity.
    ProtoChain(&'a ProtoChainIdentity),
}

impl RealmStableIdentities {
    /// Whether the run published no realm-stable identity at all.
    pub fn is_empty(&self) -> bool {
        self.shapes.is_empty() && self.proto_chains.is_empty()
    }

    /// The identity published beside `fact`, or `None` when the fact is not a
    /// shape / prototype family, or when no identity was published for that
    /// exact `(value, local id)` pair.
    ///
    /// The local-id comparison is load-bearing: an identity recorded for a
    /// *different* shape of the same value is not this fact's identity.
    pub fn for_fact(&self, fact: &Fact) -> Option<RealmStableIdentity<'_>> {
        match fact {
            Fact::ShapeFact(v, local) => self
                .shapes
                .get(v)
                .filter(|i| i.local == *local)
                .map(RealmStableIdentity::Shape),
            Fact::PrototypeFact(v, local) => self
                .proto_chains
                .get(v)
                .filter(|i| &i.local == local)
                .map(RealmStableIdentity::ProtoChain),
            _ => None,
        }
    }

    /// The canonical serialization of these identities.
    ///
    /// Contains **only** realm-stable material: the tag, the two counts, and
    /// the digests in digest order. No [`ShapeId`], no [`ValueId`], no
    /// `HashMap` iteration order — a process-local identity must never reach a
    /// serialized fact (F6). Sorting by digest rather than by key is what makes
    /// the bytes independent of the local numbering: two processes that
    /// registered the same shapes under different ids serialize identically.
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut shape_hashes: Vec<[u8; 32]> =
            self.shapes.values().map(|i| i.content.0).collect();
        shape_hashes.sort_unstable();
        let mut chain_hashes: Vec<[u8; 32]> =
            self.proto_chains.values().map(|i| i.content.0).collect();
        chain_hashes.sort_unstable();

        let mut out = Vec::with_capacity(
            REALM_IDENTITY_TAG.len() + 16 + 32 * (shape_hashes.len() + chain_hashes.len()),
        );
        out.extend_from_slice(REALM_IDENTITY_TAG);
        out.extend_from_slice(&(shape_hashes.len() as u64).to_le_bytes());
        for h in &shape_hashes {
            out.extend_from_slice(h);
        }
        out.extend_from_slice(&(chain_hashes.len() as u64).to_le_bytes());
        for h in &chain_hashes {
            out.extend_from_slice(h);
        }
        out
    }

    /// blake3 of [`RealmStableIdentities::canonical_bytes`] — the value a
    /// package manifest or cache entry compares.
    pub fn digest(&self) -> [u8; 32] {
        *blake3::hash(&self.canonical_bytes()).as_bytes()
    }
}

/// Hash one field type into a shape's content identity.
///
/// `Type` is a plain derived-`Debug` enum, so its rendering is a stable,
/// unambiguous description of the variant and its payloads — the same
/// technique `artifact::cache::world` uses to hash an instruction. The length
/// prefix keeps the encoding injective.
fn hash_type(h: &mut Hasher, ty: &Type) {
    let s = format!("{:?}", ty);
    h.update(&(s.len() as u64).to_le_bytes());
    h.update(s.as_bytes());
}

/// Re-derive the realm-stable identity a [`Fact::ShapeFact`] must carry, from
/// the model alone.
///
/// The independent checker calls this with the *claim* it was handed and the
/// model it can see, and compares the result with the recorded digest — a
/// mismatch is a rejected fact, which is what makes a forged identity (one
/// shape's digest published for another, or an extensible shape's digest
/// published for a frozen value) detectable rather than merely untrusted (F3).
///
/// The re-derivation is value-scoped for the same reason the producer's
/// publication is: the identity covers the value's integrity bits, so the
/// checker re-derives them from the model instead of trusting the payload.
pub fn rederive_shape_identity(
    model: &ObjectModel,
    v: ValueId,
    local: ShapeId,
) -> Option<ShapeContentHash> {
    // The payload's local id must be the id the registry holds for this
    // value: a fact naming some other shape is not this value's fact.
    if model.shapes.get(&v) != Some(&local) {
        return None;
    }
    model.shape_identity_for_value(v, local)
}

/// Re-derive the realm-stable identity a [`Fact::PrototypeFact`] must carry,
/// from the model alone.
///
/// Besides re-hashing, this re-derives the *chain itself*: the payload must be
/// exactly the registered chain resolved to full depth, so a truncated or
/// reordered payload is rejected here rather than hashed as published.
pub fn rederive_proto_chain_identity(
    model: &ObjectModel,
    v: ValueId,
    local: &[ShapeId],
) -> Option<ShapeContentHash> {
    // An empty chain is malformed (every object has a root).
    if local.is_empty() {
        return None;
    }
    let registered = model.proto_chains.get(&v)?;
    if model.resolve_proto_chain(registered).as_slice() != local {
        return None;
    }
    model.proto_chain_content_hash(local)
}

/// Apply integrity call sites to a model's registered states, returning the
/// per-value states that result.
///
/// `calls` maps a call-site instruction to the state that call establishes on
/// its **first argument** — the shape of all three integrity builtins
/// (`Object.freeze(o)`, `Object.seal(o)`, `Object.preventExtensions(o)`). A
/// site that is not a call, or a call with no arguments, is ignored: the map
/// is a claim about the IR, and the IR is re-checked here rather than trusted
/// (F3). Composition with the model's already-registered states is monotone
/// ([`ShapeIntegrity::most_restrictive`]), so applying the sites in any order
/// yields the same answer.
///
/// This is the shared detection both the producer and an external gate (the
/// own-property store gate in the Metal bridge) can call: the producer folds
/// the result into its model before emitting shape facts, and a gate can read
/// the result directly to decide whether a direct-offset store is still
/// spec-legal.
pub fn integrity_after_calls(
    model: &ObjectModel,
    func: &PcssaFunction,
    calls: &[(InstId, ShapeIntegrity)],
) -> BTreeMap<ValueId, ShapeIntegrity> {
    let mut out = model.value_integrity.clone();
    for &(inst, state) in calls {
        let Some(PcOp::Call { args, .. }) = func.op(inst) else {
            continue; // not a call site: the claim does not match the IR
        };
        let Some(&first) = args.first() else {
            continue; // an integrity builtin always takes the object
        };
        let entry = out.entry(first).or_insert(ShapeIntegrity::EXTENSIBLE);
        *entry = entry.most_restrictive(state);
    }
    out
}

/// Object / shape knowledge the producer consumes to emit the T2 families
/// (`ShapeFact` / `OwnDataProperty` / `PrototypeFact`). This is the same
/// shape-registry knowledge the T2 admission path uses; absent entries fail
/// closed — an object with no registered shape yields no `ShapeFact`.
#[derive(Debug, Clone, Default)]
pub struct ObjectModel {
    /// value → its exact shape (from the shape registry).
    pub shapes: BTreeMap<ValueId, ShapeId>,
    /// value → its own static data-property keys, in slot order. Dynamic keys
    /// are dropped (a dynamic key cannot pin a stable descriptor).
    pub own_props: BTreeMap<ValueId, Vec<PropertyKey>>,
    /// value → its prototype chain (ordered shape ids, root last).
    pub proto_chains: BTreeMap<ValueId, Vec<ShapeId>>,
    /// shape → the prototype chain rooted at that shape (ordered, root last).
    /// Composed onto a value's registered chain so a published
    /// [`Fact::PrototypeFact`] carries every hop the registry knows, not just
    /// the first. Absent entries leave the registered chain unchanged.
    /// Per-shape prototype chains: what follows `shape` in the registry.
    pub shape_proto_chains: HashMap<ShapeId, Vec<ShapeId>>,
    /// shape → the content its realm-stable identity is derived from. Absent
    /// entries mean the shape has **no** realm-stable identity: the producer
    /// and the independent checker both fail closed rather than hash a
    /// description they were not given.
    ///
    /// A `HashMap` for the same reason `shape_proto_chains` is one: `ShapeId`
    /// is a process-local newtype without `Ord`, and no iteration order here
    /// ever reaches a digest — [`ObjectModel::shape_content_hash`] walks the
    /// registered `proto` links, never the map.
    pub shape_content: HashMap<ShapeId, ShapeContent>,
    /// value → its object-integrity state (`Object.freeze` / `Object.seal` /
    /// `Object.preventExtensions` applied to that value).
    ///
    /// **Per value, not per shape**: integrity is per-object in the runtime
    /// (`HeapObject.flags`, copied on relocation), and none of the three
    /// builtins transitions the shape id — two objects sharing one layout can
    /// differ in frozen-ness, so a per-shape bit would claim a state of
    /// objects it was never told about. The own-property store gate reads
    /// this map; the realm-stable identity extends its digest from it
    /// ([`ObjectModel::shape_identity_for_value`]).
    ///
    /// Absent = extensible, the ordinary state. Registering a state is
    /// monotone in effect: [`ObjectModel::with_value_integrity`] keeps the
    /// more restrictive of the old and new state, so a value frozen on one
    /// path and merely sealed on another is frozen wherever either could
    /// have run.
    pub value_integrity: BTreeMap<ValueId, ShapeIntegrity>,
}

impl ObjectModel {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register the exact shape of `v`.
    pub fn with_shape(mut self, v: ValueId, shape: ShapeId) -> Self {
        self.shapes.insert(v, shape);
        self
    }

    /// Register the own static data-property keys of `v`.
    pub fn with_own_props(mut self, v: ValueId, keys: Vec<PropertyKey>) -> Self {
        self.own_props.insert(v, keys);
        self
    }

    /// Register the prototype chain of `v` (ordered, root last).
    pub fn with_proto_chain(mut self, v: ValueId, chain: Vec<ShapeId>) -> Self {
        self.proto_chains.insert(v, chain);
        self
    }

    /// Register the prototype chain rooted at `shape` (ordered, root last).
    /// Used to extend a value's registered chain to its full depth.
    pub fn with_shape_proto_chain(mut self, shape: ShapeId, chain: Vec<ShapeId>) -> Self {
        self.shape_proto_chains.insert(shape, chain);
        self
    }

    /// Register the content `shape`'s realm-stable identity is derived from.
    pub fn with_shape_content(mut self, shape: ShapeId, content: ShapeContent) -> Self {
        self.shape_content.insert(shape, content);
        self
    }

    /// Register `v`'s object-integrity state. Monotone: a value already
    /// registered in a more restrictive state keeps it, so re-registering can
    /// only ever make a gate more conservative, never less.
    pub fn with_value_integrity(mut self, v: ValueId, integrity: ShapeIntegrity) -> Self {
        self.value_integrity
            .entry(v)
            .and_modify(|old| *old = old.most_restrictive(integrity))
            .or_insert(integrity);
        self
    }

    /// The registered integrity state of `v` — extensible when the model was
    /// never told otherwise. This is what the own-property store gate reads:
    /// a frozen receiver gets no direct-offset store.
    pub fn integrity_of(&self, v: &ValueId) -> ShapeIntegrity {
        self.value_integrity.get(v).copied().unwrap_or_default()
    }

    /// The registered content of `shape`.
    pub fn shape_content(&self, shape: ShapeId) -> Option<&ShapeContent> {
        self.shape_content.get(&shape)
    }

    /// blake3 over `shape`'s content and, recursively, its prototype's
    /// identity — the realm-stable identity of the shape.
    ///
    /// The walk starts at `shape` and follows [`ShapeContent::proto`], so the
    /// digest covers the whole chain the registry knows for that shape, the
    /// same prefix a published [`Fact::PrototypeFact`] names. It is:
    ///
    /// * **cycle-safe** — a shape already on the walk is never revisited, so a
    ///   registry cycle terminates with the back edge cut;
    /// * **capped** — at [`MAX_PROTO_HOPS`], matching the published payload,
    ///   and the truncation is part of the digest, so a capped identity never
    ///   equals the identity of the same chain walked from deeper inside it;
    /// * **fail-closed** — a shape anywhere on the walk with no registered
    ///   content yields `None`; an unknown shape is never given a digest.
    ///
    /// The walk is bounded by [`MAX_PROTO_HOPS`], so it is small and needs no
    /// memoization to stay cheap.
    pub fn shape_content_hash(&self, shape: ShapeId) -> Option<ShapeContentHash> {
        // Collect the prefix first.
        let mut chain: Vec<ShapeId> = Vec::new();
        let mut truncated = false;
        let mut cur = Some(shape);
        while let Some(s) = cur {
            if chain.len() >= MAX_PROTO_HOPS {
                truncated = true;
                break;
            }
            if chain.contains(&s) {
                break; // cycle: the back edge is cut
            }
            chain.push(s);
            cur = self.shape_content.get(&s).and_then(|c| c.proto);
        }
        // Fold from the tail: a shape's identity is the hash of its content
        // *and* its prototype's identity, which is what makes the digest cover
        // the whole chain rather than only its head.
        let mut acc: Option<ShapeContentHash> = None;
        for (i, &s) in chain.iter().rev().enumerate() {
            let content = self.shape_content.get(&s)?;
            let mut h = Hasher::new();
            h.update(SHAPE_CONTENT_TAG);
            h.update(&(content.field_names.len() as u64).to_le_bytes());
            for name in &content.field_names {
                h.update(&(name.len() as u64).to_le_bytes());
                h.update(name.as_bytes());
            }
            h.update(&(content.field_types.len() as u64).to_le_bytes());
            for ty in &content.field_types {
                hash_type(&mut h, ty);
            }
            match acc {
                None => {
                    h.update(&[0u8]);
                }
                Some(proto) => {
                    h.update(&[1u8]);
                    h.update(&proto.0);
                }
            }
            // Only the head of the walk records the cap: the digest describes
            // exactly the prefix that would be published from here.
            let is_head = i + 1 == chain.len();
            h.update(&[u8::from(is_head && truncated)]);
            acc = Some(ShapeContentHash(*h.finalize().as_bytes()));
        }
        acc
    }

    /// The realm-stable identity published beside `v`'s [`Fact::ShapeFact`]:
    /// the shape's content digest, extended by `v`'s object-integrity bits
    /// when they are not the ordinary extensible state.
    ///
    /// This is where the frozen/sealed/non-extensible bits enter the
    /// content-hashed identity (audit-parity REPORT §2.4). It is **per value**
    /// because integrity is per-object in the runtime, and the extension is
    /// conditional so the digest of an extensible shape is bit-for-bit the
    /// digest its content always had — no existing identity moves, and a
    /// restricted state produces a digest no extensible shape of the same
    /// layout can produce. A consumer that compares identities across realms
    /// therefore cannot mistake a frozen shape for the extensible one, and the
    /// independent checker (which re-derives through this same function)
    /// rejects a digest published for the wrong state rather than trusting it
    /// (F3).
    ///
    /// Fails closed exactly as [`ObjectModel::shape_content_hash`] does: a
    /// shape with no registered content has no identity at all.
    pub fn shape_identity_for_value(&self, v: ValueId, shape: ShapeId) -> Option<ShapeContentHash> {
        let content = self.shape_content_hash(shape)?;
        let Some(byte) = self.integrity_of(&v).hash_byte() else {
            // Extensible: the content digest *is* the identity.
            return Some(content);
        };
        let mut h = Hasher::new();
        h.update(SHAPE_INTEGRITY_TAG);
        h.update(&content.0);
        h.update(&[byte]);
        Some(ShapeContentHash(*h.finalize().as_bytes()))
    }

    /// blake3 over the realm-stable identity of every shape in `chain`, in
    /// chain order — the realm-stable identity of the chain.
    ///
    /// Order-sensitive by design: a chain and its reverse are different
    /// prototypes, exactly as [`crate::ir::guards::proto_chain_hash`] treats
    /// them. Fails closed when the chain is empty or any shape on it has no
    /// registered content.
    pub fn proto_chain_content_hash(&self, chain: &[ShapeId]) -> Option<ShapeContentHash> {
        if chain.is_empty() {
            return None;
        }
        let mut h = Hasher::new();
        h.update(PROTO_CHAIN_CONTENT_TAG);
        h.update(&(chain.len() as u64).to_le_bytes());
        for &s in chain {
            h.update(&self.shape_content_hash(s)?.0);
        }
        Some(ShapeContentHash(*h.finalize().as_bytes()))
    }

    /// Extend a prototype chain through the per-shape chains the model
    /// carries, so a published [`Fact::PrototypeFact`] names every hop the
    /// registry knows rather than only the first.
    ///
    /// The walk is cycle-safe (a shape already in the chain is never
    /// repeated) and capped at [`MAX_PROTO_HOPS`]. With no shape chains
    /// registered the resolution is the identity, so the existing
    /// single-hop emission is unchanged. The model is expected to be
    /// self-consistent (a shape's registered chain agrees with any value
    /// chain that shape appears in) — the same trust the single-hop
    /// emission already places in `ObjectModel::proto_chains`.
    ///
    /// Public so the independent checker can re-derive a published chain
    /// instead of trusting the payload (F3).
    pub fn resolve_proto_chain(&self, chain: &[ShapeId]) -> Vec<ShapeId> {
        let mut out: Vec<ShapeId> = Vec::with_capacity(chain.len());
        for &shape in chain {
            self.extend_proto_chain(&mut out, shape);
        }
        out
    }

    /// Append `shape`, then everything the model registers beyond it.
    fn extend_proto_chain(&self, out: &mut Vec<ShapeId>, shape: ShapeId) {
        if out.len() >= MAX_PROTO_HOPS || out.contains(&shape) {
            return;
        }
        out.push(shape);
        let Some(deeper) = self.shape_proto_chains.get(&shape).cloned() else {
            return;
        };
        for next in deeper {
            if out.len() >= MAX_PROTO_HOPS {
                return;
            }
            self.extend_proto_chain(out, next);
        }
    }
}

/// Walks a read-only PC-SSA function view and establishes the T1/T2 fact
/// families, each with a replayable witness.
pub struct FactProducer<'a> {
    func: &'a PcssaFunction,
    model: ObjectModel,
    /// Per-instruction effect summaries. Optional: the effect-dependent
    /// families (`StableBacking`, `CallTarget`) fail closed without them,
    /// exactly as the landed per-family checkers do.
    effects: HashMap<InstId, EffectSummary>,
    /// Direct call-site → callee, the per-site projection of the closed-world
    /// call graph. Optional: without it no `CallTarget` is published.
    call_targets: BTreeMap<InstId, FuncId>,
    /// Induction variable → the loop-bound witness that established its
    /// interval. Filled by the loop pass, consumed by the typed-array pass.
    loop_ivs: BTreeMap<ValueId, FactWitness>,
    /// Call-site instruction → the object-integrity state that call
    /// establishes on its first argument (`Object.freeze` / `Object.seal` /
    /// `Object.preventExtensions`). Supplied by the caller, which is the only
    /// layer that can resolve a callee *name*: PC-SSA `PcOp::Call` carries
    /// ValueIds, and the fact image a caller builds may omit calls entirely.
    /// Empty means the producer publishes no integrity extension, which is
    /// the same fail-closed rule every other optional input follows.
    integrity_calls: BTreeMap<InstId, ShapeIntegrity>,
    /// The realm-stable identities published beside the shape / prototype
    /// facts this run emits (F6/C3). Filled during emission, so it describes
    /// exactly what was published and nothing else.
    identities: RealmStableIdentities,
    out: Vec<ProducedFact>,
    next_id: u64,
}

impl<'a> FactProducer<'a> {
    pub fn new(func: &'a PcssaFunction, model: ObjectModel) -> Self {
        Self {
            func,
            model,
            effects: HashMap::new(),
            call_targets: BTreeMap::new(),
            loop_ivs: BTreeMap::new(),
            integrity_calls: BTreeMap::new(),
            identities: RealmStableIdentities::default(),
            out: Vec::new(),
            next_id: 0,
        }
    }

    /// Supply the per-instruction effect summaries the effect-dependent
    /// families consult. Without them those families are not published at all
    /// (an unknown effect is never treated as a benign one).
    pub fn with_effects(mut self, effects: HashMap<InstId, EffectSummary>) -> Self {
        self.effects = effects;
        self
    }

    /// Supply the direct call targets established by the closed-world call
    /// graph: call-site instruction → the one callee the whole-program
    /// analysis proved for that site.
    ///
    /// This is sound only while the graph is closed — built against the
    /// current world hash with no `MutationKind::Code` since
    /// (`CallGraph::is_closed`). The caller owns that check; the producer
    /// only refuses to publish anything for a site the map does not name.
    pub fn with_direct_call_targets(mut self, targets: BTreeMap<InstId, FuncId>) -> Self {
        self.call_targets = targets;
        self
    }

    /// Supply the integrity call sites: instruction → the state
    /// `Object.freeze` / `Object.seal` / `Object.preventExtensions` establishes
    /// on that call's first argument.
    ///
    /// The caller resolves the builtin by name and hands over only the sites
    /// it resolved; the producer re-checks that each named site really is a
    /// call with an argument and ignores it otherwise, so a stale or forged
    /// entry cannot invent a state for a value the IR never froze. The state
    /// is applied to the producer's model before any shape fact is emitted,
    /// which is what makes the realm-stable identity published beside that
    /// fact cover the bits.
    ///
    /// A caller that already knows a value's state (a whole-program view, or
    /// a runtime-observed freeze) registers it directly on the
    /// [`ObjectModel`] with [`ObjectModel::with_value_integrity`] instead;
    /// both routes compose monotonically.
    ///
    /// **The registration route is the one a verified pipeline should use.**
    /// The independent checker re-derives a published identity from the model
    /// it can see, and it cannot see this map — so a digest published off a
    /// call-site map is only re-derivable by a checker handed the same map.
    /// Registering the state on the model puts the evidence where the checker
    /// already looks, which is what the own-property store gate
    /// (`opt::t2_property`, and the Metal bridge's `Op::Store` gate) reads as
    /// well. The call-site form exists for a producer whose caller resolves
    /// builtin names and is willing to hand the checker the same resolution.
    pub fn with_integrity_calls(mut self, calls: BTreeMap<InstId, ShapeIntegrity>) -> Self {
        self.integrity_calls = calls;
        self
    }

    /// Establish every fact the producer can prove. Deterministic: values are
    /// visited in `ValueId` order, blocks in `BlockId` order.
    pub fn produce(self) -> Vec<ProducedFact> {
        self.produce_with_identities().0
    }

    /// [`FactProducer::produce`], keeping the realm-stable identities
    /// published beside the shape / prototype facts.
    ///
    /// The two halves are returned together because they are one claim: the
    /// grammar payload carries the process-local id the in-process consumers
    /// need, and the identities carry the content-derived digest that survives
    /// a process boundary (F6/C3). A consumer that serializes the fact
    /// serializes the identity with it.
    pub fn produce_with_identities(mut self) -> (Vec<ProducedFact>, RealmStableIdentities) {
        // Integrity first: the state a call establishes must be in the model
        // before the shape facts are emitted, because the identity published
        // beside a shape fact covers it.
        self.run_integrity_facts();
        self.run_value_facts();
        self.run_loop_facts();
        self.run_backing_facts();
        self.run_call_facts();
        self.run_typed_array_facts();
        (self.out, self.identities)
    }

    /// The realm-stable identities this run published. Callable before
    /// [`FactProducer::produce`] consumes the producer, for a consumer that
    /// wants the identities without the facts.
    pub fn realm_stable_identities(&self) -> &RealmStableIdentities {
        &self.identities
    }

    // ---- fact construction ------------------------------------------------

    /// Publish one claim. The same claim with the same witness is published
    /// once: a second copy carries no additional evidence (two call sites
    /// naming one callee value, say), and downstream consumers — the
    /// transform validator's kill-set derivation, the fact-count reports —
    /// should see a set of claims, not a multiset.
    fn emit(&mut self, fact: Fact, witness: FactWitness) {
        if self.out.iter().any(|p| p.fact == fact && p.witness == witness) {
            return;
        }
        let id = FactId(self.next_id);
        self.next_id += 1;
        self.out.push(ProducedFact { id, fact, witness });
    }

    fn def_inst(&self, v: ValueId) -> Option<InstId> {
        self.func.value_defs.get(&v).and_then(|d| d.as_instruction())
    }

    fn def_op(&self, v: ValueId) -> Option<&PcOp> {
        self.def_inst(v).and_then(|i| self.func.op(i))
    }

    /// The integer value of `v` when it is an integer constant.
    fn const_int(&self, v: ValueId) -> Option<i64> {
        match self.def_op(v) {
            Some(PcOp::Const { val: PcConst::Int(c) }) => Some(*c),
            _ => None,
        }
    }

    // ---- op-semantic + constant facts -------------------------------------

    /// Apply the supplied integrity call sites to the model, before any shape
    /// fact is emitted. Deterministic: sites are visited in `InstId` order
    /// (`integrity_calls` is a `BTreeMap`), and the composition is monotone,
    /// so the order cannot change the answer.
    fn run_integrity_facts(&mut self) {
        if self.integrity_calls.is_empty() {
            return;
        }
        let calls: Vec<(InstId, ShapeIntegrity)> = self
            .integrity_calls
            .iter()
            .map(|(&inst, &state)| (inst, state))
            .collect();
        let merged = integrity_after_calls(&self.model, self.func, &calls);
        for (v, state) in merged {
            self.model.value_integrity.insert(v, state);
        }
    }

    fn run_value_facts(&mut self) {
        // `value_defs` is a BTreeMap: deterministic ValueId order.
        let values: Vec<ValueId> = self.func.value_defs.keys().copied().collect();
        for v in values {
            let Some(inst) = self.def_inst(v) else {
                continue; // params / φ / entry / internal defs: fail closed
            };
            let Some(op) = self.func.op(inst).cloned() else {
                continue;
            };
            self.produce_for_op(v, inst, &op);
        }
    }

    fn produce_for_op(&mut self, v: ValueId, inst: InstId, op: &PcOp) {
        match op {
            // ---- allocations: the "AllocObject" pattern -------------------
            PcOp::Alloc { .. } | PcOp::AllocArray { .. } => {
                let is_array = matches!(op, PcOp::AllocArray { .. });
                // NonNull + ValueType (object-ness / natural type).
                self.emit(Fact::NonNull(v), FactWitness::DefiningOp { inst });
                let ty = if is_array {
                    Type::ArrayObject(ElemKind::PackedObject)
                } else {
                    Type::GenericObject
                };
                self.emit(Fact::ValueType(v, ty), FactWitness::DefiningOp { inst });
                // ShapeFact / OwnDataProperty / PrototypeFact — sourced from
                // the shape registry (ObjectModel); absent → fail closed.
                if let Some(&shape) = self.model.shapes.get(&v) {
                    self.emit(Fact::ShapeFact(v, shape), FactWitness::DefiningOp { inst });
                    // The realm-stable identity goes out beside the fact, and
                    // only when the model can actually derive one: a shape
                    // with no registered content keeps its fact and gains no
                    // identity, which is the same fail-closed rule the fact
                    // itself follows.
                    //
                    // The identity is value-scoped: it covers `v`'s
                    // object-integrity bits, so a frozen allocation publishes
                    // a digest no extensible allocation of the same layout
                    // publishes (audit-parity REPORT §2.4).
                    if let Some(content) = self.model.shape_identity_for_value(v, shape) {
                        self.identities
                            .shapes
                            .insert(v, ShapeIdentity { local: shape, content });
                    }
                }
                if let Some(keys) = self.model.own_props.get(&v).cloned() {
                    for key in keys {
                        // A dynamic key cannot pin a stable descriptor: the
                        // landed checker rejects it as malformed.
                        if !matches!(key, PropertyKey::Dynamic) {
                            self.emit(
                                Fact::OwnDataProperty(v, key),
                                FactWitness::DefiningOp { inst },
                            );
                        }
                    }
                }
                if let Some(chain) = self.model.proto_chains.get(&v).cloned() {
                    // An empty chain is malformed (every object has a root).
                    if !chain.is_empty() {
                        // Publish the chain at full depth: every hop the
                        // registry knows, not only the first.
                        let resolved = self.model.resolve_proto_chain(&chain);
                        self.emit(
                            Fact::PrototypeFact(v, resolved.clone()),
                            FactWitness::DefiningOp { inst },
                        );
                        if let Some(content) = self.model.proto_chain_content_hash(&resolved) {
                            self.identities.proto_chains.insert(
                                v,
                                ProtoChainIdentity { local: resolved, content },
                            );
                        }
                    }
                }
            }

            // ---- integer constants: constant propagation ------------------
            PcOp::Const { val: PcConst::Int(c) } => {
                let c = *c;
                self.emit(Fact::NonNull(v), FactWitness::Constant { inst, value: c });
                self.emit(
                    Fact::ValueType(v, Type::I64 { range: None }),
                    FactWitness::Constant { inst, value: c },
                );
                self.emit(Fact::ExactInteger(v), FactWitness::Constant { inst, value: c });
                self.emit(Fact::IntRange(v, c, c), FactWitness::Constant { inst, value: c });
                if c >= 0 {
                    // `c` is a provably in-bounds index in the half-open
                    // interval [c, c+1).
                    if let Some(hi) = c.checked_add(1) {
                        self.emit(
                            Fact::InBounds(v, c as u64, hi as u64),
                            FactWitness::Constant { inst, value: c },
                        );
                    }
                }
            }
            // Integral float constant is an exact integer value (and F64).
            PcOp::Const { val: PcConst::Float(f) }
                if f.is_finite() && f.fract() == 0.0 && *f >= i64::MIN as f64 && *f <= i64::MAX as f64 =>
            {
                self.emit(Fact::NonNull(v), FactWitness::Constant { inst, value: *f as i64 });
                self.emit(Fact::ValueType(v, Type::F64), FactWitness::Constant { inst, value: *f as i64 });
                self.emit(
                    Fact::ExactInteger(v),
                    FactWitness::Constant { inst, value: *f as i64 },
                );
            }
            // Non-integral float constant: F64, non-null, but not an integer.
            PcOp::Const { val: PcConst::Float(_) } => {
                self.emit(Fact::NonNull(v), FactWitness::DefiningOp { inst });
                self.emit(Fact::ValueType(v, Type::F64), FactWitness::DefiningOp { inst });
            }
            // Non-null, non-numeric constants (string / bool).
            PcOp::Const { val: PcConst::Str(_) } => {
                self.emit(Fact::NonNull(v), FactWitness::DefiningOp { inst });
                self.emit(
                    Fact::ValueType(v, Type::Latin1String),
                    FactWitness::DefiningOp { inst },
                );
            }
            PcOp::Const { val: PcConst::Bool(_) } => {
                self.emit(Fact::NonNull(v), FactWitness::DefiningOp { inst });
                self.emit(Fact::ValueType(v, Type::Bool), FactWitness::DefiningOp { inst });
            }
            // Null / Undefined: nothing sound to claim.

            // ---- arithmetic (JS numeric semantics → F64) ------------------
            PcOp::Add { .. }
            | PcOp::Sub { .. }
            | PcOp::Mul { .. }
            | PcOp::Div { .. }
            | PcOp::Mod { .. }
            | PcOp::Neg { .. } => {
                self.emit(Fact::NonNull(v), FactWitness::DefiningOp { inst });
                self.emit(Fact::ValueType(v, Type::F64), FactWitness::DefiningOp { inst });
            }

            // ---- checked arithmetic → I64 (the landed checker does not
            // model checked results as exact integers, so no ExactInteger
            // here: an unprovable fact is absent, never assumed) ----------
            PcOp::CheckedAdd { .. } | PcOp::CheckedMul { .. } => {
                self.emit(Fact::NonNull(v), FactWitness::DefiningOp { inst });
                self.emit(
                    Fact::ValueType(v, Type::I64 { range: None }),
                    FactWitness::DefiningOp { inst },
                );
            }

            // ---- array length → non-negative exact integer ----------------
            PcOp::ArrayLength { .. } => {
                self.emit(Fact::NonNull(v), FactWitness::DefiningOp { inst });
                self.emit(
                    Fact::ValueType(v, Type::I64 { range: None }),
                    FactWitness::DefiningOp { inst },
                );
                self.emit(Fact::ExactInteger(v), FactWitness::DefiningOp { inst });
            }

            // ---- comparisons → bool ---------------------------------------
            PcOp::Eq { .. }
            | PcOp::Ne { .. }
            | PcOp::Lt { .. }
            | PcOp::Le { .. }
            | PcOp::Gt { .. }
            | PcOp::Ge { .. } => {
                self.emit(Fact::NonNull(v), FactWitness::DefiningOp { inst });
                self.emit(Fact::ValueType(v, Type::Bool), FactWitness::DefiningOp { inst });
            }

            // Load / Call / Param / Phi / GetProp / SetProp / typed-array /
            // control-flow / Other: the result is not statically known — fail
            // closed, emit nothing.
            _ => {}
        }
    }

    // ---- loop-bound facts -------------------------------------------------

    fn run_loop_facts(&mut self) {
        let succs = self.successors();
        let preds = self.predecessors(&succs);
        // Deterministic BlockId order.
        let headers: Vec<BlockId> = self.func.blocks.keys().copied().collect();
        for header in headers {
            if !self.is_loop_header(header, &preds, &succs) {
                continue;
            }
            self.produce_loop_for_header(header, &preds, &succs);
        }
    }

    /// Blocks every path from the function entry passes through `h` to
    /// reach — the blocks `h` dominates, `h` included.
    ///
    /// Computed by deleting `h` from the graph: whatever is still reachable
    /// from the entry did not need `h`, so it is not dominated by it. This is
    /// what tells a *back edge* (`p → h` with `h` dominating `p`) apart from
    /// a re-entry edge, which matters for a nested loop: the inner loop's
    /// pre-header sits inside the outer loop, so the inner header is
    /// reachable from it, yet the edge is a forward edge carrying the inner
    /// loop's entry constant.
    fn dominated_by(
        &self,
        h: BlockId,
        succs: &BTreeMap<BlockId, Vec<BlockId>>,
    ) -> BTreeSet<BlockId> {
        let mut avoiding: BTreeSet<BlockId> = BTreeSet::new();
        let mut stack = vec![self.func.entry];
        while let Some(b) = stack.pop() {
            if !avoiding.insert(b) {
                continue;
            }
            if b == h {
                continue; // `h` is deleted: nothing beyond it counts
            }
            if let Some(s) = succs.get(&b) {
                stack.extend(s.iter().copied());
            }
        }
        let mut all: BTreeSet<BlockId> = BTreeSet::new();
        let mut stack = vec![self.func.entry];
        while let Some(b) = stack.pop() {
            if !all.insert(b) {
                continue;
            }
            if let Some(s) = succs.get(&b) {
                stack.extend(s.iter().copied());
            }
        }
        all.difference(&avoiding).copied().collect()
    }

    /// Whether every back edge into `header` is taken only while the header
    /// guard holds.
    ///
    /// The loop-bound interval is derived from the guard, so it describes the
    /// IV only on the paths the guard admits. A latch reachable from the
    /// guard-**false** side without passing through the header again (an
    /// inverted branch, a `continue` on the exit path, a second entry that
    /// re-enters the loop) can carry an IV the guard already rejected, and a
    /// loop that runs *while* the guard is false walks the IV away from the
    /// bound — publishing a finite interval for it would be a lie, so such a
    /// header gets no loop facts at all.
    ///
    /// The header itself is a barrier: a path that leaves the false side and
    /// comes back through the header re-evaluates the guard before it can
    /// reach a latch, which is exactly the shape of a nested loop (the inner
    /// loop's exit runs the outer increment and re-enters the inner header).
    fn only_the_guard_true_side_loops_back(
        &self,
        header: BlockId,
        preds: &BTreeMap<BlockId, Vec<BlockId>>,
        succs: &BTreeMap<BlockId, Vec<BlockId>>,
    ) -> bool {
        let Some(Terminator::CondBranch { then: _, r#else, .. }) =
            self.func.terminators.get(&header)
        else {
            return false; // no guard: nothing to range against
        };
        let escaped = self.outside_the_guard(header, *r#else, succs);
        let dominated = self.dominated_by(header, succs);
        let Some(ps) = preds.get(&header) else {
            return false;
        };
        // At least one back edge (the caller checked), and no back edge is
        // reachable from the false side without re-entering the header.
        let backs: Vec<BlockId> = ps
            .iter()
            .copied()
            .filter(|p| dominated.contains(p))
            .collect();
        !backs.is_empty() && backs.iter().all(|p| !escaped.contains(p))
    }

    /// The blocks reachable from `from` with `header` as a barrier: the header
    /// is recorded (a path may pass through it) but never expanded, so
    /// nothing beyond it is reachable here. This is the region the header's
    /// guard does not cover.
    fn outside_the_guard(
        &self,
        header: BlockId,
        from: BlockId,
        succs: &BTreeMap<BlockId, Vec<BlockId>>,
    ) -> BTreeSet<BlockId> {
        let mut out: BTreeSet<BlockId> = BTreeSet::new();
        let mut stack = vec![from];
        while let Some(b) = stack.pop() {
            if !out.insert(b) {
                continue;
            }
            if b == header {
                continue; // the guard is re-evaluated here: not outside it
            }
            if let Some(s) = succs.get(&b) {
                stack.extend(s.iter().copied());
            }
        }
        out
    }

    /// block → successor blocks, from each terminator.
    fn successors(&self) -> BTreeMap<BlockId, Vec<BlockId>> {
        let mut succs: BTreeMap<BlockId, Vec<BlockId>> = BTreeMap::new();
        for (&b, term) in &self.func.terminators {
            let targets: Vec<BlockId> = match term {
                Terminator::Jump { target } => vec![*target],
                Terminator::CondBranch { then, r#else, .. } => vec![*then, *r#else],
                Terminator::Switch { cases, default, .. } => {
                    let mut v: Vec<BlockId> = cases.iter().map(|(_, b)| *b).collect();
                    v.push(*default);
                    v
                }
                Terminator::TryEnter { body, catch, finally } => {
                    let mut v = vec![*body, *catch];
                    if let Some(f) = finally {
                        v.push(*f);
                    }
                    v
                }
                Terminator::Return { .. } | Terminator::Throw { .. } | Terminator::Unreachable => {
                    vec![]
                }
            };
            succs.insert(b, targets);
        }
        succs
    }

    fn predecessors(&self, succs: &BTreeMap<BlockId, Vec<BlockId>>) -> BTreeMap<BlockId, Vec<BlockId>> {
        let mut preds: BTreeMap<BlockId, Vec<BlockId>> = BTreeMap::new();
        for (b, targets) in succs {
            for t in targets {
                preds.entry(*t).or_default().push(*b);
            }
        }
        preds
    }

    /// Blocks reachable from `start` through ≥ 1 edge.
    fn reachable_from(&self, start: BlockId, succs: &BTreeMap<BlockId, Vec<BlockId>>) -> BTreeSet<BlockId> {
        let mut seen: BTreeSet<BlockId> = BTreeSet::new();
        let mut stack: Vec<BlockId> = succs.get(&start).cloned().unwrap_or_default();
        while let Some(b) = stack.pop() {
            if seen.insert(b) {
                if let Some(s) = succs.get(&b) {
                    stack.extend(s.iter().copied());
                }
            }
        }
        seen
    }

    /// A block is a loop header when some predecessor is reachable from it
    /// (that edge is a back edge, so the block heads a cycle).
    fn is_loop_header(
        &self,
        h: BlockId,
        preds: &BTreeMap<BlockId, Vec<BlockId>>,
        succs: &BTreeMap<BlockId, Vec<BlockId>>,
    ) -> bool {
        let Some(ps) = preds.get(&h) else {
            return false;
        };
        let reach = self.reachable_from(h, succs);
        ps.iter().any(|p| reach.contains(p))
    }

    /// Range every induction variable the counted loop at `header` proves.
    ///
    /// The header's φ-nodes are read in **both** representations the IR uses:
    /// the canonical block registry (`func.phis`, operands keyed by `EdgeId`,
    /// which `lower::bytecode_to_pcssa` builds) and the *instruction form* — a
    /// `PcOp::Phi` instruction placed in the header block, which is what the
    /// T1 pipeline (`opt::fact_producers`, `opt::t1_mem`, `opt::t5_loop`,
    /// `opt::escape`) and its test images carry. Reading only the registry
    /// left every genuine loop in that representation unrivalled — the gap
    /// the T1-mem round pinned. A φ result seen in one form is never
    /// re-processed in the other, so an image carrying both stays
    /// deterministic and claim-free of duplicates.
    ///
    /// Nothing about the recognition depends on the representation: the
    /// operands are matched by *value* (the back-edge operand is the one
    /// defined as `iv ± const`; every other operand must be the same integer
    /// constant), so a φ whose operand list names no real predecessor edge
    /// can only make the analysis more conservative, never unsound.
    fn produce_loop_for_header(
        &mut self,
        header: BlockId,
        preds: &BTreeMap<BlockId, Vec<BlockId>>,
        succs: &BTreeMap<BlockId, Vec<BlockId>>,
    ) {
        // The only way back into the header must be the guard-true side: a
        // latch reachable while the guard is false carries an IV the guard
        // already rejected, and no finite interval would be sound.
        if !self.only_the_guard_true_side_loops_back(header, preds, succs) {
            return;
        }
        // (φ result, its operand values) for every φ at this header, in the
        // two representations, canonical first.
        let mut candidates: Vec<(ValueId, Vec<ValueId>)> = Vec::new();
        let mut seen: BTreeSet<ValueId> = BTreeSet::new();
        if let Some(phis) = self.func.phis.get(&header) {
            for phi in phis {
                if seen.insert(phi.result) {
                    candidates.push((phi.result, phi.operands.values().copied().collect()));
                }
            }
        }
        for &inst in self.func.blocks.get(&header).into_iter().flatten() {
            let Some(PcOp::Phi { operands }) = self.func.op(inst) else {
                continue;
            };
            // A φ whose result is not registered cannot be traced to a use,
            // so it establishes nothing.
            let Some(iv) = self.func.inst_result(inst) else {
                continue;
            };
            if seen.insert(iv) {
                candidates.push((iv, operands.clone()));
            }
        }
        for (iv, operands) in candidates {
            // The increment: exactly one φ operand must be `iv + step` (or
            // `step + iv`) with `step` an integer constant — that operand is
            // the back-edge value. Zero, or several *disagreeing* such
            // operands: fail closed. Several back edges carrying the *same*
            // increment value (a diamond whose arms both fall through to one
            // hoisted `iv + step`) are one increment, so they are admitted.
            let mut increments: BTreeMap<ValueId, i64> = BTreeMap::new();
            for ov in &operands {
                if let Some(step) = self.increment_step(*ov, iv) {
                    increments.insert(*ov, step);
                }
            }
            if increments.len() != 1 {
                continue;
            }
            let (back_val, step) = increments.into_iter().next().unwrap();
            // The entry values: every other φ operand must be an integer
            // constant, and they must all be the *same* constant. A
            // non-constant entry value leaves the IV unbounded below, and two
            // different entry constants make the visited extent depend on
            // which edge was taken (a falling loop entered at 9 and at 5, or
            // a strided loop whose entries land on different phases) — a
            // single `init` cannot describe both, so fail closed.
            let mut init: Option<i64> = None;
            let mut ok = true;
            for ov in &operands {
                if *ov == back_val {
                    continue;
                }
                match self.const_int(*ov) {
                    Some(c) => match init {
                        None => init = Some(c),
                        Some(m) if m == c => {}
                        Some(_) => {
                            ok = false;
                            break;
                        }
                    },
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            let Some(init) = init.filter(|_| ok) else {
                continue;
            };
            // The guard: the header's branch compares `iv` against a bound.
            let Some((bound, inclusive, upward)) = self.guard_of(header, iv) else {
                continue;
            };
            // A rising IV needs a rising guard (and vice versa); otherwise the
            // loop never terminates and a finite interval would be a lie.
            if (step > 0) != upward {
                continue;
            }
            let witness = FactWitness::LoopBound { header, iv, init, step, bound, inclusive };
            let Some((lo, hi)) = witness.loop_interval() else {
                continue;
            };
            // Remember the evidence so the typed-array pass can reuse it for
            // an index that is this induction variable.
            self.loop_ivs.insert(iv, witness.clone());
            // The induction variable is an exact integer in [lo, hi].
            self.emit(Fact::ExactInteger(iv), witness.clone());
            self.emit(Fact::IntRange(iv, lo, hi), witness.clone());
            // A non-negative IV is a provably in-bounds index in the
            // half-open interval over every value it holds at the header.
            if let Some((lo_idx, hi_idx)) = witness.loop_index_bounds() {
                self.emit(Fact::InBounds(iv, lo_idx, hi_idx), witness);
            }
        }
    }

    /// If `v` is defined by `iv + step` (or `step + iv`) with `step` an
    /// integer constant, return the step. A falling loop's increment
    /// `iv - k` yields the negative step `-k`; `k - iv` is not an increment.
    fn increment_step(&self, v: ValueId, iv: ValueId) -> Option<i64> {
        match self.def_op(v)? {
            PcOp::Add { a, b } | PcOp::CheckedAdd { a, b } => {
                if *a == iv {
                    self.const_int(*b)
                } else if *b == iv {
                    self.const_int(*a)
                } else {
                    None
                }
            }
            PcOp::Sub { a, b } => {
                if *a == iv {
                    self.const_int(*b).map(|k| k.wrapping_neg())
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// The header's branch guard as `(bound, inclusive, upward)`, where
    /// `upward` means the loop continues while `iv` rises toward `bound`.
    fn guard_of(&self, header: BlockId, iv: ValueId) -> Option<(i64, bool, bool)> {
        let term = self.func.terminators.get(&header)?;
        let cond = match term {
            Terminator::CondBranch { cond, .. } => *cond,
            _ => return None,
        };
        let op = self.def_op(cond)?;
        let (a, b, kind) = match op {
            PcOp::Lt { a, b } => (*a, *b, CmpKind::Lt),
            PcOp::Le { a, b } => (*a, *b, CmpKind::Le),
            PcOp::Gt { a, b } => (*a, *b, CmpKind::Gt),
            PcOp::Ge { a, b } => (*a, *b, CmpKind::Ge),
            _ => return None,
        };
        // One operand is the IV, the other an integer bound.
        let (bound, iv_is_a) = if a == iv {
            (self.const_int(b)?, true)
        } else if b == iv {
            (self.const_int(a)?, false)
        } else {
            return None;
        };
        // Normalize to (inclusive, upward). `upward` = loop continues while iv
        // rises toward bound.
        let (inclusive, upward) = match (kind, iv_is_a) {
            (CmpKind::Lt, true) => (false, true),    // iv < bound
            (CmpKind::Lt, false) => (false, false),  // bound < iv  → iv > bound
            (CmpKind::Le, true) => (true, true),     // iv <= bound
            (CmpKind::Le, false) => (true, false),   // bound <= iv → iv >= bound
            (CmpKind::Gt, true) => (false, false),   // iv > bound
            (CmpKind::Gt, false) => (false, true),   // bound > iv  → iv < bound
            (CmpKind::Ge, true) => (true, false),    // iv >= bound
            (CmpKind::Ge, false) => (true, true),    // bound >= iv → iv <= bound
        };
        Some((bound, inclusive, upward))
    }

    // ---- stable-backing facts ----------------------------------------------

    /// Establish [`Fact::StableBacking`] for every array/typed-array-like
    /// value whose backing store the IR proves cannot detach, resize or
    /// free.
    ///
    /// The landed per-family checker (`ir::facts::witness::stable_backing`)
    /// accepts the claim only when **no instruction in the function** is a
    /// `Call` (re-entry can detach or resize — F1/C1), a store to this
    /// array's elements, or a property store on it, and every instruction
    /// carries a supplied effect summary free of re-entry, suspension and
    /// shared memory. The producer mirrors that scan exactly and fails
    /// closed without supplied summaries: an unknown effect is never treated
    /// as a benign one.
    fn run_backing_facts(&mut self) {
        if self.effects.is_empty() {
            return; // no effect knowledge: nothing here is publishable
        }
        // Candidate subjects: the values the checker accepts as array-like,
        // visited in deterministic ValueId order.
        let subjects: Vec<(ValueId, InstId)> = self
            .func
            .value_defs
            .iter()
            .filter_map(|(&v, d)| {
                let inst = d.as_instruction()?;
                match self.func.op(inst)? {
                    PcOp::AllocArray { .. } | PcOp::TypedArrayKind { .. } => Some((v, inst)),
                    _ => None,
                }
            })
            .collect();
        for (v, inst) in subjects {
            if self.backing_is_stable(v) {
                self.emit(Fact::StableBacking(v), FactWitness::DefiningOp { inst });
            }
        }
    }

    /// Mirror of the landed `check_stable_backing` region scan. `false` at
    /// the first invalidator: a call anywhere in the function, a store to
    /// this array's elements, a property store on it, an effect flagging
    /// re-entry / suspension / shared memory, or a missing effect summary.
    fn backing_is_stable(&self, v: ValueId) -> bool {
        for insts in self.func.blocks.values() {
            for &inst in insts {
                match self.func.op(inst) {
                    Some(PcOp::Call { .. }) => return false,
                    Some(PcOp::StoreElem { arr, .. }) | Some(PcOp::TypedArrayStore { arr, .. })
                        if *arr == v =>
                    {
                        return false;
                    }
                    Some(PcOp::SetProp { obj, .. }) if *obj == v => return false,
                    _ => {}
                }
                match self.effects.get(&inst) {
                    Some(e) => {
                        if e.may_reenter || e.may_suspend || e.may_access_shared_memory {
                            return false;
                        }
                    }
                    None => return false,
                }
            }
        }
        true
    }

    // ---- call-target facts -------------------------------------------------

    /// Establish [`Fact::CallTarget`] for every direct call site whose one
    /// callee the closed-world call graph established.
    ///
    /// The landed checker accepts the claim only when no instruction in the
    /// function may call user code, re-enter or suspend (F1/C1: a callback
    /// return could otherwise consume a stale target assumption) and the
    /// callee value's own definition is statically stable — not a call, a
    /// load, or a property read. The producer mirrors that scan, re-grounds
    /// the supplied site against the IR (the site must be a call naming the
    /// supplied callee — F3), and fails closed without supplied effect
    /// summaries.
    fn run_call_facts(&mut self) {
        if self.effects.is_empty() {
            return; // no effect knowledge: nothing here is publishable
        }
        // Deterministic InstId order (the map is a BTreeMap).
        let sites: Vec<(InstId, FuncId)> =
            self.call_targets.iter().map(|(&i, &f)| (i, f)).collect();
        for (inst, func_id) in sites {
            // The site must be a call, and the recorded callee must be the
            // value that call names.
            let callee = match self.func.op(inst) {
                Some(PcOp::Call { callee, .. }) => *callee,
                _ => continue,
            };
            // The callee's definition must be statically stable.
            match self.def_op(callee) {
                Some(PcOp::Call { .. }) | Some(PcOp::Load { .. }) | Some(PcOp::GetProp { .. }) => {
                    continue;
                }
                Some(_) => {}
                None => continue,
            }
            if !self.no_reentering_effects() {
                continue;
            }
            // The witness must name the instruction that defines the
            // subject (the callee value); a φ- or parameter-defined callee
            // has none, so the claim is not replayable — fail closed.
            let Some(def) = self.def_inst(callee) else {
                continue;
            };
            self.emit(
                Fact::CallTarget(callee, func_id),
                FactWitness::DefiningOp { inst: def },
            );
        }
    }

    /// Mirror of the landed `check_call_target` effect scan: no instruction
    /// in the function may call user code, re-enter or suspend; a missing
    /// summary fails closed.
    fn no_reentering_effects(&self) -> bool {
        for insts in self.func.blocks.values() {
            for &inst in insts {
                match self.effects.get(&inst) {
                    Some(e) => {
                        if e.may_call_user_code || e.may_reenter || e.may_suspend {
                            return false;
                        }
                    }
                    None => return false,
                }
            }
        }
        true
    }

    // ---- typed-array bounds facts ------------------------------------------

    /// Establish [`Fact::InBounds`] for a typed-array index whose proven
    /// interval lies inside the receiver's *proven* length.
    ///
    /// The length is established the way the landed T1 producers establish
    /// it (`opt::fact_producers::array_const_len`): an `AllocArray` whose
    /// length is a non-negative integer constant, traced through a
    /// `TypedArrayKind` view to its underlying buffer and through a φ only
    /// when every operand agrees. It is never invented — a receiver with no
    /// established length gets no fact.
    ///
    /// Two index shapes are covered:
    ///
    /// * **A constant index** `c` with `0 <= c < len` publishes the
    ///   length-established bounds `[0, len)` — the claim that names the
    ///   buffer's extent. (The value pass publishes only the vacuous
    ///   `[c, c+1)`; a consumer that intersects the two reads `[c, c]`.)
    /// * **An induction-variable index** publishes the loop's full interval
    ///   `[lo, hi+1)`, and only when that interval fits the proven length.
    ///   The loop witness pins the payload to exactly that interval (the
    ///   replay harness re-derives it), so a length-clipped payload is
    ///   unpublishable: when the interval can reach the length, the pass
    ///   publishes nothing rather than a claim it cannot replay.
    fn run_typed_array_facts(&mut self) {
        // φ results are registered as `InternalDefinition`, so `def_op`
        // cannot see them: build the reverse map (result → operand values).
        // Both representations contribute: the block registry and the
        // instruction form (`PcOp::Phi` placed in a block), so a φ of
        // buffers or of lengths resolves whichever form the image uses.
        let mut phi_operands: BTreeMap<ValueId, Vec<ValueId>> = BTreeMap::new();
        for phis in self.func.phis.values() {
            for phi in phis {
                phi_operands
                    .entry(phi.result)
                    .or_default()
                    .extend(phi.operands.values().copied());
            }
        }
        for insts in self.func.blocks.values() {
            for &inst in insts {
                if let Some(PcOp::Phi { operands }) = self.func.op(inst) {
                    if let Some(v) = self.func.inst_result(inst) {
                        phi_operands
                            .entry(v)
                            .or_default()
                            .extend(operands.iter().copied());
                    }
                }
            }
        }
        // Sites in deterministic block / instruction order. The block is
        // kept: an induction-variable index is only in bounds where the loop
        // guard has been shown to hold.
        let mut sites: Vec<(BlockId, ValueId, ValueId)> = Vec::new();
        for (&b, insts) in &self.func.blocks {
            for &inst in insts {
                match self.func.op(inst) {
                    Some(PcOp::TypedArrayLoad { arr, idx })
                    | Some(PcOp::TypedArrayStore { arr, idx, .. }) => sites.push((b, *arr, *idx)),
                    _ => {}
                }
            }
        }
        let succs = self.successors();
        for (site, arr, idx) in sites {
            let Some(len) = self.established_len(arr, &phi_operands, &mut BTreeSet::new()) else {
                continue; // the length is not proven: never invent one
            };
            // A constant index publishes the length-established bounds.
            // (`const_int` succeeds only for an instruction-defined integer
            // constant, so the witness's defining instruction exists.)
            if let Some(c) = self.const_int(idx) {
                if let Some(inst) = self.def_inst(idx) {
                    if c >= 0 && (c as u64) < len {
                        let fact = Fact::InBounds(idx, 0, len);
                        let witness = FactWitness::Constant { inst, value: c };
                        if !self.already_published(&fact, &witness) {
                            self.emit(fact, witness);
                        }
                    }
                }
                continue;
            }
            // An induction-variable index: the loop's full interval, gated
            // on the proven length.
            let Some(witness) = self.loop_ivs.get(&idx).cloned() else {
                continue;
            };
            let Some((lo_idx, hi_idx)) = witness.loop_index_bounds() else {
                continue;
            };
            if hi_idx > len {
                continue; // the interval can reach the length: no claim
            }
            // The access must sit where the guard has been shown to hold.
            // The loop interval is guard-relative — it covers the values the
            // IV takes *while the loop continues* — so an access outside that
            // region (after the loop, where the IV holds the exit value, or
            // on a path the guard does not cover) gets no claim.
            let FactWitness::LoopBound { header, .. } = &witness else {
                continue;
            };
            let Some(Terminator::CondBranch { r#else, .. }) =
                self.func.terminators.get(header)
            else {
                continue;
            };
            if site == *header {
                continue; // the φ value here can be the exit value
            }
            let outside = self.outside_the_guard(*header, *r#else, &succs);
            if outside.contains(&site) {
                continue;
            }
            let fact = Fact::InBounds(idx, lo_idx, hi_idx);
            if !self.already_published(&fact, &witness) {
                self.emit(fact, witness);
            }
        }
    }

    /// The proven element count of the buffer named by `arr`, or `None` when
    /// the IR does not establish one. Traces a `TypedArrayKind` view to its
    /// underlying buffer, and a φ only when every operand establishes the
    /// same length (each operand resolved against its own copy of the path,
    /// so two edges naming the same buffer still agree). Cycle-safe.
    fn established_len(
        &self,
        arr: ValueId,
        phi_operands: &BTreeMap<ValueId, Vec<ValueId>>,
        visited: &mut BTreeSet<ValueId>,
    ) -> Option<u64> {
        if !visited.insert(arr) {
            return None; // cycle: fail closed
        }
        // A typed-array view names its underlying buffer.
        if let Some(PcOp::TypedArrayKind { arr: inner, .. }) = self.def_op(arr) {
            let inner = *inner;
            return self.established_len(inner, phi_operands, visited);
        }
        // The allocation itself: its length must be an established constant.
        if let Some(PcOp::AllocArray { len }) = self.def_op(arr) {
            let len = *len;
            return self.const_len(len, phi_operands, visited);
        }
        // A φ of buffers: every operand must establish the same length.
        let operands = phi_operands.get(&arr)?.clone();
        let mut agreed: Option<u64> = None;
        for ov in operands {
            let n = self.established_len(ov, phi_operands, &mut visited.clone())?;
            match agreed {
                None => agreed = Some(n),
                Some(a) if a == n => {}
                _ => return None,
            }
        }
        agreed
    }

    /// A non-negative integer constant length value — the value itself, or a
    /// φ whose operands all agree on one.
    fn const_len(
        &self,
        v: ValueId,
        phi_operands: &BTreeMap<ValueId, Vec<ValueId>>,
        visited: &mut BTreeSet<ValueId>,
    ) -> Option<u64> {
        if let Some(c) = self.const_int(v) {
            return (c >= 0).then_some(c as u64);
        }
        let operands = phi_operands.get(&v)?.clone();
        if !visited.insert(v) {
            return None;
        }
        let mut agreed: Option<u64> = None;
        for ov in operands {
            let n = self.const_len(ov, phi_operands, &mut visited.clone())?;
            match agreed {
                None => agreed = Some(n),
                Some(a) if a == n => {}
                _ => return None,
            }
        }
        agreed
    }

    /// Whether an identical claim (same fact, same witness) is already in
    /// the output. The producer never publishes one claim twice: a duplicate
    /// adds no evidence and only noise to the proof package.
    fn already_published(&self, fact: &Fact, witness: &FactWitness) -> bool {
        self.out
            .iter()
            .any(|pf| &pf.fact == fact && &pf.witness == witness)
    }

    // ---- deeper prototype chains -------------------------------------------

    // NOTE — why a prototype-chain fact carries no producer-side
    // invalidation gate.
    //
    // The `PcOp` vocabulary has no prototype-mutation instruction: the only
    // prototype-aware ops are the *guards* (`GuardPrototypeIntact`, whose
    // `chain_hash` is exactly the invalidation trigger the consumer re-checks
    // at runtime). So there is no IR signal the producer could key a gate on,
    // and inventing one from `SetProp` would be wrong in both directions:
    //
    // * a `SetProp` on the receiver may be an ordinary own-property write,
    //   which leaves the chain intact (the landed T2 path specializes such a
    //   site and relies on the published `PrototypeFact` to do it); and
    // * a `__proto__` write is indistinguishable from it in this vocabulary.
    //
    // Gating on it would silently withdraw a fact the landed T2 admission
    // path needs, so the chain fact stays sourced from
    // `ObjectModel::proto_chains` alone — the same trust the single-hop
    // emission already placed there — and invalidation remains the guard's
    // job, where the vocabulary puts it.
}

#[derive(Clone, Copy)]
enum CmpKind {
    Lt,
    Le,
    Gt,
    Ge,
}