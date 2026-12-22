//! T1-mem — typed-memory elimination over PC-SSA (BASELINE Phase 7.1 / FINAL.md §7 T1).
//!
//! This is the *producer* side of the typed-memory package: a focused pass
//! that rewrites a typed-array element load/store (`PcOp::TypedArrayLoad` /
//! `PcOp::TypedArrayStore`) into a raw unboxed access at a computed byte
//! offset (`*(data_ptr + index * scale)`) when — and only when — the full
//! fact set proves it. It mirrors the landed `llvm_entry` T1 admission rules
//! (`src/bin/jx/llvm_entry.rs`) and the shared witness checker
//! (`opt::t1_numeric::check_t1_facts`), but adds the rigor the Metal bridge
//! relies on for a *memory* rewrite:
//!
//! * **InBounds vs an ESTABLISHED length.** The pass never trusts an
//!   `InBounds` witness as the bound. It independently re-derives the
//!   receiver's constant element count (`fact_producers::array_const_len`) and
//!   proves the index interval sits inside `[0, established_len)`. A forged
//!   `InBounds(v, 0, 1000)` against a length-16 buffer is rejected because
//!   the re-derived length is 16, not because the witness "looked wrong".
//! * **Computed offset.** The rewrite carries the element `scale` (8 for
//!   `Float64Array`, 4 for `Int32Array`, …) and licenses the byte offset
//!   `index * scale` only under a `NoByteOffsetOverflow` witness.
//! * **Access extent / tail.** The last element's byte extent
//!   `[(hi)*scale, (hi+1)*scale)` is proven to lie inside the buffer's byte
//!   size, so a partial tail element can never read or write past the backing
//!   store.
//! * **Strict FP.** The rewrite is a single scalar load/store. It never
//!   reassociates, fuses or vectorizes floating-point ops, so NaN payloads and
//!   signed zeros round-trip bit-exactly (contract C5).
//! * **GC pin.** A compacting GC may relocate a live backing store, so a
//!   `GcPin` witness is mandatory; `StableBacking` alone is never enough.
//!
//! Soundness disciplines carried from `opt::t1_pass`:
//!
//! * **No fabricated witnesses.** `GcPin`/`NonNull` are not derivable from
//!   `StableBacking`/`TypedArrayKind`; a missing witness is a fallback to a
//!   runtime helper call, never a guess.
//! * **Total coverage.** Every discovered site ends up in `applied` or
//!   `helper_calls`; nothing is silently dropped (`T1MemReport::covers_every_site`).
//! * **Never self-validated.** The pass proposes; the `IndependentVerifier`
//!   (`ir::pcssa::transform`) disposes of the effect refinement, and the
//!   independent replay in `tests/verify/t1_mem.rs` re-derives every fact
//!   from the raw IR (finding F3: a valid fact is not automatically a valid
//!   rewrite).

use crate::ir::facts::grammar::FactId;
use crate::ir::pcssa::cfg::Cfg;
use crate::ir::pcssa::effects::{EffectSummary, Location};
use crate::ir::pcssa::ids::{BlockId, InstId, ValueId};
use crate::ir::pcssa::ops::PcOp;
use crate::ir::pcssa::transform::{
    validate_transformation, CorrectnessRoute, IndependentVerifier, Transform, TransformId,
};
use crate::opt::fact_producers::{array_const_len, produce_facts, FactInput};
use crate::opt::t1_numeric::T1Fact;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// The byte size of one element of a typed-array kind, or `None` for a kind
/// this pass does not lower (an unknown kind is a fallback, never a guess).
pub fn elem_scale(kind: &str) -> Option<i64> {
    match kind {
        "Float64Array" => Some(8),
        "Int32Array" | "Uint32Array" | "Float32Array" => Some(4),
        "Int16Array" | "Uint16Array" => Some(2),
        "Int8Array" | "Uint8Array" | "Uint8ClampedArray" => Some(1),
        _ => None,
    }
}

/// Load or store — the two typed-memory rules this pass admits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum T1MemKind {
    Load,
    Store,
}

/// One admitted PC-SSA function, in the shape the pass consumes. The four
/// CFG-shaped fields are exactly [`FactInput`], so fact production and the
/// established-length re-derivation need no adaptation layer.
#[derive(Clone, Copy)]
pub struct T1MemFunction<'a> {
    pub cfg: &'a Cfg,
    pub insts: &'a HashMap<InstId, PcOp>,
    pub inst_block: &'a HashMap<InstId, BlockId>,
    pub value_inst: &'a HashMap<ValueId, InstId>,
    pub effects: &'a HashMap<InstId, EffectSummary>,
    /// Witnesses the pass may not fabricate (`NonNull`, `GcPin`, `InBounds`, …).
    pub supplied: &'a HashSet<T1Fact>,
    /// Each witness → its grammar `FactId`, for C3 proof-package references.
    pub fact_ids: &'a BTreeMap<T1Fact, FactId>,
}

impl<'a> T1MemFunction<'a> {
    /// The [`FactInput`] view over the same CFG (fact production + length).
    pub fn fact_input(&self) -> FactInput<'a> {
        FactInput {
            cfg: self.cfg,
            insts: self.insts,
            inst_block: self.inst_block,
            value_inst: self.value_inst,
        }
    }
}

/// One discovered typed-array access site.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct T1MemSite {
    pub inst: InstId,
    pub kind: T1MemKind,
    /// `[buffer, index]` for a load; `[buffer, index, value]` for a store.
    pub operands: Vec<ValueId>,
}

/// A witness-gated typed-memory rewrite: the raw access the pass licensed,
/// with the computed byte geometry and the C3 proof-package references.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct T1MemTransform {
    pub inst: InstId,
    pub kind: T1MemKind,
    /// The typed-array receiver (the `AllocArray`/buffer value).
    pub buffer: ValueId,
    /// The element index value.
    pub index: ValueId,
    /// The stored value (store only).
    pub value: Option<ValueId>,
    /// The exact element kind, e.g. `"Float64Array"`.
    pub elem_kind: &'static str,
    /// Bytes per element (8 for f64, 4 for i32, …).
    pub scale: i64,
    /// The re-derived constant element count the access is proven within.
    pub established_len: u64,
    /// The witnesses this rewrite relies on.
    pub facts: Vec<T1Fact>,
    /// C3 proof-package fact references (grammar `FactId`s), sorted.
    pub fact_refs: Vec<FactId>,
}

impl T1MemTransform {
    /// The instruction this transform rewrites.
    pub fn inst(&self) -> InstId {
        self.inst
    }
    /// The witnesses this transform relies on.
    pub fn facts(&self) -> &[T1Fact] {
        &self.facts
    }
}

impl Transform for T1MemTransform {
    fn id(&self) -> TransformId {
        // Deterministic hash of variant + inst (DefaultHasher uses fixed keys,
        // so the same transform always gets the same id — rule 7).
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (self.kind as u8).hash(&mut h);
        self.inst.hash(&mut h);
        TransformId((h.finish() & 0xffff_ffff) as u32)
    }
    fn correctness_route(&self) -> CorrectnessRoute {
        CorrectnessRoute::DirectProof
    }
}

/// Why a candidate was not applied. Always specific — a fallback names the
/// missing witness, never "not optimized".
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum T1MemRejectReason {
    /// The op is not a typed-array load/store, or its operands are malformed.
    NoCandidate,
    /// The receiver's length is not a compile-time constant, so the access
    /// extent cannot be proven within the buffer.
    NonConstantLength { buffer: ValueId },
    /// The element kind is not one this pass lowers.
    UnknownElemKind { buffer: ValueId, kind: &'static str },
    /// Two distinct element kinds are witnessed for one buffer — a
    /// contradiction, so the site falls back rather than guessing.
    AmbiguousElemKind { buffer: ValueId },
    /// The witness check failed; carries every missing/violated fact.
    MissingFacts(Vec<T1Fact>),
    /// `apply_t1_mem` refused (instruction absent from the effect map).
    ApplyFailed,
    /// The `IndependentVerifier` refused the effect refinement.
    VerifierRejected(crate::ir::pcssa::transform::ValidationError),
}

/// One rejected candidate (the op falls back to a runtime helper call).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct T1MemRejection {
    pub inst: InstId,
    pub kind: T1MemKind,
    pub reason: T1MemRejectReason,
}

/// The result of running the T1-mem pass over one function.
#[derive(Debug, Clone, Default)]
pub struct T1MemReport {
    /// Rewrites that passed witness-check + verifier validation, in site order.
    pub applied: Vec<T1MemTransform>,
    /// Candidates that fell back to a helper call, in the same order.
    pub rejected: Vec<T1MemRejection>,
    /// Instructions that must be lowered through a runtime helper call.
    pub helper_calls: Vec<InstId>,
    /// C3 proof-package fact references per rewritten instruction.
    pub fact_refs: BTreeMap<InstId, Vec<FactId>>,
    /// Witnesses the applied transforms actually relied on.
    pub facts_used: BTreeSet<T1Fact>,
    /// Witnesses relied on but absent from `fact_ids` — they cannot be
    /// serialized into a proof package, so the artifact must not claim them.
    pub unresolved_facts: BTreeSet<T1Fact>,
    /// Effect map after every applied transform.
    pub effects_after: HashMap<InstId, EffectSummary>,
}

impl T1MemReport {
    /// True when every discovered site is accounted for: applied or helper.
    /// A `false` result means the pass silently dropped an op — a bug.
    pub fn covers_every_site(&self, sites: &[T1MemSite]) -> bool {
        let mut covered: BTreeSet<InstId> = BTreeSet::new();
        covered.extend(self.applied.iter().map(|t| t.inst));
        covered.extend(self.helper_calls.iter().copied());
        sites.iter().all(|s| covered.contains(&s.inst))
    }
}

/// Does fact `f` mention any of `subjects`?
fn mentions(f: &T1Fact, subjects: &[ValueId]) -> bool {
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

/// The witnesses attached to `subjects`, in deterministic order.
fn declared_facts(facts: &HashSet<T1Fact>, subjects: &[ValueId]) -> Vec<T1Fact> {
    let mut out: Vec<T1Fact> = facts
        .iter()
        .filter(|f| mentions(f, subjects))
        .copied()
        .collect();
    out.sort();
    out
}

/// The fact set the pass works with: producer facts, the one legal derivation
/// (`TypedArrayKind` → `ExactType`), and the caller-supplied witnesses.
/// Nothing else is ever invented.
pub fn build_fact_set(f: &T1MemFunction) -> HashSet<T1Fact> {
    let mut facts = produce_facts(&f.fact_input());
    // TypedArrayKind *is* the exact-type witness for a typed array: the same
    // claim ("this receiver is exactly a Float64Array") in the shape the
    // witness checker consumes.
    let derived: Vec<T1Fact> = facts
        .iter()
        .filter_map(|fact| match fact {
            T1Fact::TypedArrayKind(arr, kind) => Some(T1Fact::ExactType(*arr, *kind)),
            _ => None,
        })
        .collect();
    facts.extend(derived);
    facts.extend(f.supplied.iter().copied());
    facts
}

/// Every typed-array access site in `f`, in deterministic order (blocks by id,
/// instructions in block order).
pub fn discover_t1_mem_sites(f: &T1MemFunction) -> Vec<T1MemSite> {
    let mut sites = Vec::new();
    let mut blocks: Vec<BlockId> = (0..f.cfg.block_count()).map(BlockId).collect();
    blocks.sort_by_key(|b| b.0);
    for block in blocks {
        for &inst in &f.cfg.block(block).instructions {
            let Some(op) = f.insts.get(&inst) else { continue };
            let site = match op {
                PcOp::TypedArrayLoad { arr, idx } => Some(T1MemSite {
                    inst,
                    kind: T1MemKind::Load,
                    operands: vec![*arr, *idx],
                }),
                PcOp::TypedArrayStore { arr, idx, val } => Some(T1MemSite {
                    inst,
                    kind: T1MemKind::Store,
                    operands: vec![*arr, *idx, *val],
                }),
                _ => None,
            };
            if let Some(site) = site {
                sites.push(site);
            }
        }
    }
    sites.sort_by_key(|s| s.inst.0);
    sites
}

/// The exact element kind of `buffer` from the merged fact set, rejecting a
/// contradiction (two distinct kinds for one buffer) rather than guessing.
///
/// The fact producer hardcodes `"Float64Array"` for every typed-array op
/// (`opt::fact_producers::produce_facts`), so a caller that knows better may
/// supply a more specific `TypedArrayKind` witness. Two *distinct* kinds for
/// the same buffer is a contradiction, never a choice: the site falls back to
/// a helper call. Picking one out of a `HashSet` would make the pass
/// nondeterministic (rule 7).
fn elem_kind_of(
    facts: &HashSet<T1Fact>,
    buffer: ValueId,
) -> Result<&'static str, T1MemRejectReason> {
    let kinds: BTreeSet<&'static str> = facts
        .iter()
        .filter_map(|f| match f {
            T1Fact::TypedArrayKind(v, k) if *v == buffer => Some(*k),
            _ => None,
        })
        .collect();
    match kinds.len() {
        0 => Err(T1MemRejectReason::NoCandidate),
        // Exactly one kind: take it without unwrapping (no panic path).
        1 => match kinds.iter().next() {
            Some(k) => Ok(*k),
            None => Err(T1MemRejectReason::NoCandidate),
        },
        // Two distinct kinds for one buffer: a contradiction, not a choice.
        _ => Err(T1MemRejectReason::AmbiguousElemKind { buffer }),
    }
}
/// scale and — critically — the ESTABLISHED length. Returns `Err(reason)` when
/// the site cannot even be shaped into a candidate (non-constant length or an
/// unknown element kind): those are sound fallbacks, never guesses.
pub fn candidate_transform(
    site: &T1MemSite,
    facts: &HashSet<T1Fact>,
    input: &FactInput,
) -> Result<T1MemTransform, T1MemRejectReason> {
    let (buffer, index, value) = match site.kind {
        T1MemKind::Load => {
            let (Some(&buffer), Some(&index)) = (site.operands.first(), site.operands.get(1)) else {
                return Err(T1MemRejectReason::NoCandidate);
            };
            (buffer, index, None)
        }
        T1MemKind::Store => {
            let (Some(&buffer), Some(&index), Some(&value)) =
                (site.operands.first(), site.operands.get(1), site.operands.get(2))
            else {
                return Err(T1MemRejectReason::NoCandidate);
            };
            (buffer, index, Some(value))
        }
    };

    // The exact element kind (the ExactType witness for a typed array).
    let elem_kind = elem_kind_of(facts, buffer)?;
    let scale = elem_scale(elem_kind).ok_or(T1MemRejectReason::UnknownElemKind {
        buffer,
        kind: elem_kind,
    })?;

    // Re-derive the ESTABLISHED length. A non-constant length is never a
    // typed-memory candidate: the access extent cannot be proven within the
    // buffer, so the access falls back to a helper call.
    let established_len = array_const_len(input, buffer)
        .ok_or(T1MemRejectReason::NonConstantLength { buffer })?;

    Ok(T1MemTransform {
        inst: site.inst,
        kind: site.kind,
        buffer,
        index,
        value,
        elem_kind,
        scale,
        established_len,
        facts: declared_facts(facts, &site.operands),
        fact_refs: Vec::new(),
    })
}

/// Witness checker: verifier-side re-derivation of the required facts. Every
/// fact the transform declares must be present, plus the variant-specific
/// requirements. Mirrors `opt::t1_numeric::check_t1_facts` and the `llvm_entry`
/// admission, with the added InBounds-vs-established-length rigor.
///
/// Returns `Err(missing)` listing every missing/violated fact, deterministically
/// ordered.
pub fn check_t1_mem_facts(
    t: &T1MemTransform,
    known_facts: &HashSet<T1Fact>,
    effects: &HashMap<InstId, EffectSummary>,
) -> Result<(), Vec<T1Fact>> {
    let mut missing: BTreeSet<T1Fact> = BTreeSet::new();

    // (1) Every declared fact must be witnessed in the known set.
    for f in &t.facts {
        if !known_facts.contains(f) {
            missing.insert(*f);
        }
    }

    // (2) Variant-required facts on buffer and index.
    for f in [
        T1Fact::NonNull(t.buffer),
        T1Fact::ExactType(t.buffer, t.elem_kind),
        T1Fact::StableBacking(t.buffer),
        T1Fact::GcPin(t.buffer),
        T1Fact::ExactInteger(t.index),
    ] {
        if !known_facts.contains(&f) {
            missing.insert(f);
        }
    }

    // (3) Index interval: a non-negative low end (the emitter traps on the
    // *unsigned* `index >= length`, so a negative low end is never safe).
    // Every `IntRange` witness for the index must agree — a `HashSet` has no
    // order, so checking only one would make the verdict nondeterministic.
    let ranges: Vec<(i64, i64)> = known_facts
        .iter()
        .filter_map(|f| match f {
            T1Fact::IntRange(v, lo, hi) if *v == t.index => Some((*lo, *hi)),
            _ => None,
        })
        .collect();
    if ranges.is_empty() {
        missing.insert(T1Fact::IntRange(t.index, i64::MIN, i64::MAX));
    }
    for (lo, hi) in &ranges {
        if *lo < 0 || *lo > *hi {
            missing.insert(T1Fact::IntRange(t.index, *lo, *hi));
        }
    }

    // (4) InBounds vs the ESTABLISHED length. The witness payload is half-open
    // `[blo, bhi)` (grammar.rs). The pass never trusts it as the bound: it
    // requires EVERY witness not to over-claim the re-derived length, and it
    // proves the index interval sits inside `[0, established_len)` directly.
    // A forged `InBounds(v, 0, 1000)` against a length-16 buffer is rejected
    // here — the re-derived length is 16, not 1000 — no matter which other
    // (honest) `InBounds` witnesses happen to sit beside it in the set.
    let bounds: Vec<(u64, u64)> = known_facts
        .iter()
        .filter_map(|f| match f {
            T1Fact::InBounds(v, blo, bhi) if *v == t.index => Some((*blo, *bhi)),
            _ => None,
        })
        .collect();
    if bounds.is_empty() {
        missing.insert(T1Fact::InBounds(t.index, 0, u64::MAX));
    }
    for (blo, bhi) in &bounds {
        if *bhi > t.established_len {
            missing.insert(T1Fact::InBounds(t.index, *blo, *bhi));
        }
    }
    // Authoritative soundness: EVERY inclusive index interval must lie inside
    // `[0, established_len)`. `index == len` fails here (`hi == len`).
    for (lo, hi) in &ranges {
        if *lo < 0 || *hi < *lo || (*hi as u64) >= t.established_len {
            missing.insert(T1Fact::InBounds(t.index, 0, t.established_len));
        }
    }

    // (5) Access extent / tail handling: the last element's byte extent
    // `[hi*scale, (hi+1)*scale)` must lie inside `[0, established_len*scale)`,
    // so a partial tail element can never touch bytes past the backing store.
    for (lo, hi) in &ranges {
        if *lo >= 0 && *hi >= *lo {
            let max_byte = (*hi as u128 + 1) * (t.scale as u128);
            let buf_bytes = (t.established_len as u128) * (t.scale as u128);
            if max_byte > buf_bytes {
                missing.insert(T1Fact::InBounds(t.index, 0, t.established_len));
            }
        }
    }

    // (6) The scaled byte offset must be proven overflow-free.
    if !known_facts.contains(&T1Fact::NoByteOffsetOverflow(t.buffer, t.index, t.scale)) {
        missing.insert(T1Fact::NoByteOffsetOverflow(t.buffer, t.index, t.scale));
    }

    // (7) Effect gate: a raw typed-memory access must not re-enter, suspend,
    // call user code / the host, or touch shared memory. Any of those can run
    // arbitrary code that detaches, resizes or frees the backing store —
    // invalidating StableBacking and the GC pin between fact establishment and
    // the access. (Allocation and safepoints are NOT gated here: `GcPin` is
    // what licenses those, and dropping them is a legitimate refinement the
    // `IndependentVerifier` accepts.)
    match effects.get(&t.inst) {
        None => {
            missing.insert(T1Fact::StableBacking(t.buffer));
        }
        Some(e) => {
            if e.may_reenter
                || e.may_suspend
                || e.may_access_shared_memory
                || e.may_call_user_code
                || e.may_call_host
            {
                // Re-entry invalidates StableBacking + the GC pin.
                missing.insert(T1Fact::StableBacking(t.buffer));
                missing.insert(T1Fact::GcPin(t.buffer));
            }
            if matches!(t.kind, T1MemKind::Store)
                && !e.writes.contains(&Location::Elements(t.buffer))
            {
                // A raw store must actually write the buffer's elements.
                missing.insert(T1Fact::StableBacking(t.buffer));
            }
        }
    }

    if missing.is_empty() {
        Ok(())
    } else {
        Err(missing.into_iter().collect())
    }
}

/// Apply a validated transform to an effect map (the actual rewrite): returns
/// the new effect map. A raw load reads only `Elements(buffer)`; a raw store
/// additionally writes `Elements(buffer)`. Both are pure — no throw, call,
/// re-entry, suspension, allocation or safepoint once the facts hold (strict
/// FP: a single scalar access, no reassociation).
///
/// Performs no validation of its own — only ever called after
/// [`check_t1_mem_facts`] has passed and the verifier accepted the refinement.
pub fn apply_t1_mem(
    t: &T1MemTransform,
    before: &HashMap<InstId, EffectSummary>,
) -> Option<HashMap<InstId, EffectSummary>> {
    if !before.contains_key(&t.inst) {
        return None;
    }
    let mut after = before.clone();
    let mut e = EffectSummary::pure();
    e.reads.insert(Location::Elements(t.buffer));
    if matches!(t.kind, T1MemKind::Store) {
        e.writes.insert(Location::Elements(t.buffer));
    }
    after.insert(t.inst, e);
    Some(after)
}

/// Witness-check, apply, and verifier-validate one candidate — structured so
/// the pass can record *why* a candidate fell back.
pub fn run_t1_mem_checked(
    t: &T1MemTransform,
    known_facts: &HashSet<T1Fact>,
    effects: &HashMap<InstId, EffectSummary>,
    verifier: &mut IndependentVerifier,
) -> Result<HashMap<InstId, EffectSummary>, T1MemRejectReason> {
    if let Err(missing) = check_t1_mem_facts(t, known_facts, effects) {
        return Err(T1MemRejectReason::MissingFacts(missing));
    }
    let after = apply_t1_mem(t, effects).ok_or(T1MemRejectReason::ApplyFailed)?;
    validate_transformation(verifier, t, effects, &after, None)
        .map(|()| after)
        .map_err(T1MemRejectReason::VerifierRejected)
}

/// Record the C3 proof-package references for one applied transform, and
/// return them so the transform itself is self-describing.
fn record_fact_refs(
    report: &mut T1MemReport,
    inst: InstId,
    t: &mut T1MemTransform,
    fact_ids: &BTreeMap<T1Fact, FactId>,
) -> Vec<FactId> {
    let mut refs: Vec<FactId> = Vec::new();
    for fact in t.facts() {
        report.facts_used.insert(*fact);
        match fact_ids.get(fact) {
            Some(id) => refs.push(*id),
            // A witness with no grammar FactId cannot be serialized into the
            // proof package; the artifact must not claim it.
            None => {
                report.unresolved_facts.insert(*fact);
            }
        }
    }
    refs.sort_by_key(|id| id.0);
    refs.dedup();
    t.fact_refs = refs.clone();
    report.fact_refs.insert(inst, refs.clone());
    refs
}

/// Run the T1-mem typed-memory package over one admitted PC-SSA function.
///
/// Deterministic: sites are visited in instruction-id order, so the report's
/// vectors and the resulting effect map are reproducible (rule 7).
pub fn run_t1_mem_pass(f: &T1MemFunction, verifier: &mut IndependentVerifier) -> T1MemReport {
    let facts = build_fact_set(f);
    let input = f.fact_input();
    let sites = discover_t1_mem_sites(f);
    let mut report = T1MemReport::default();
    let mut current = f.effects.clone();

    for site in &sites {
        match candidate_transform(site, &facts, &input) {
            Err(reason) => {
                report.rejected.push(T1MemRejection {
                    inst: site.inst,
                    kind: site.kind,
                    reason,
                });
                report.helper_calls.push(site.inst);
            }
            Ok(t) => match run_t1_mem_checked(&t, &facts, &current, verifier) {
                Ok(after) => {
                    let mut t = t;
                    record_fact_refs(&mut report, site.inst, &mut t, f.fact_ids);
                    report.applied.push(t);
                    current = after;
                }
                Err(reason) => {
                    report.rejected.push(T1MemRejection {
                        inst: site.inst,
                        kind: site.kind,
                        reason,
                    });
                    report.helper_calls.push(site.inst);
                }
            },
        }
    }

    report.effects_after = current;
    report
}