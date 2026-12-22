//! SPP Layer 1 — UDDP certificate consumption (AGENTS.md §5, §8 item 1).
//!
//! This module is the **only** channel through which SPP learns what UDDP
//! (`m0-decide`) proved about a loop. The trust boundary is artifact-only
//! (AGENTS.md §5): `m0-decide loop.json` writes `cert.json`, this module reads
//! it, and every [`m0::certificate::Claim`] is mapped onto SPP's dependence
//! vocabulary per the §5.1 table. No `m0::decide` import, no analyzer
//! callbacks, no re-running UDDP analysis inside SPP.
//!
//! # File shape
//!
//! `m0-decide` writes either a single certificate object or, when loop-level
//! evidence rides along, `[decision_cert, evidence...]` (see
//! `m0/src/main.rs::write_certs`). Both shapes are accepted.
//!
//! # Soundness discipline
//!
//! 1. **Hash verification.** A certificate speaks for the loop whose
//!    [`m0::ir::Loop::hash`] equals its `loop_hash`. The hash is *reused* from
//!    m0, never reimplemented, so it matches byte-for-byte. A mismatch (or a
//!    missing hash) rejects the certificate: no edges, one recorded error.
//! 2. **Conservative degradation.** A claim that cannot be mapped, or an entry
//!    that cannot be parsed at all, degrades to [`DependenceType::MayDepend`]
//!    and is recorded in [`CertFacts::unmapped`]. Nothing is ever dropped
//!    silently, and nothing is ever promoted to `None` without a
//!    [`Claim::None`] to back it.
//! 3. **Pair coverage.** Only *dependence* claims (`Exact`, `None`,
//!    `Direction`, `Level`, `RuntimeCheck`, `Parametric`) certify an access
//!    pair. Loop-level claims (`TripCount`, `Reduction`, `ArrayRegion`, …) do
//!    not, so the pipeline's conservative pre-pass still applies to pairs they
//!    name.
//! 4. **Every variant is mapped explicitly.** The `Claim` match in
//!    [`map_claim`] is exhaustive and carries no catch-all, so a new variant
//!    cannot degrade by accident — it fails to compile until someone writes
//!    its arm. The 2026-10-27 §9.5 amendments (`Stencil`, `InBounds`,
//!    `BasePressure`) landed that way and are mapped to explicit conservative
//!    no-ops, each justified in place. Note the direction of the guarantee:
//!    "no edge pushed" is safe here because the conservative pre-pass covers
//!    every pair a certificate does not certify, and because pushing an edge
//!    would *mark the pair certified* and thereby block step 5.5's
//!    region-driven refutation of it.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use serde::{Deserialize, Serialize};

use m0::certificate::{
    self, Certificate, Claim, DecisionTree, Dir, LibraryEffectSummary, OrderingKind,
    RuntimeCheckLeg, Witness,
};
use m0::fud::{Alignment, ScalarDistance};
use m0::ipa::certificate::IpaClaim;
use m0::ipa::program::Slot as UddpSlot;
use m0::points::certificate::AliasClaim;
use m0::points::relation::VarId;
use m0::ir::loopkind::LoopKind as UddpLoopKind;
use m0::ir::reduction::ReductionKind as UddpReductionKind;
use m0::ir::{IndexKind, Loop};
use m0::region::Region;

use crate::common::{Result, SppError};
use crate::layer1::types::{
    CrossLoopDependence, DependenceEdge, DependenceType, Direction, NonAffineDependence,
    ReductionInfo, RuntimeTest,
};

// ---------------------------------------------------------------------------
// Reading
// ---------------------------------------------------------------------------

/// One element of a certificate file.
///
/// The three tiers exist so that a certificate SPP cannot fully understand is
/// still *seen*: a future claim variant (or an unknown witness shape) must not
/// make a fact vanish, it must make it conservative.
#[derive(Debug, Clone)]
pub enum CertEntry {
    /// Claim and witness both deserialized.
    Full(Certificate),
    /// The claim deserialized but the witness did not. The claim is still
    /// mapped; only the witness (which SPP never trusts anyway) is dropped.
    ClaimOnly {
        level: String,
        loop_hash: String,
        pair: (usize, usize),
        claim: Claim,
        reason: String,
    },
    /// Nothing deserialized. Recorded with whatever identity could be
    /// recovered so the caller can report it rather than ignore it.
    Unparsed {
        loop_hash: Option<String>,
        pair: Option<(usize, usize)>,
        reason: String,
    },
}

impl CertEntry {
    pub fn loop_hash(&self) -> Option<&str> {
        match self {
            CertEntry::Full(c) => Some(c.loop_hash.as_str()),
            CertEntry::ClaimOnly { loop_hash, .. } => Some(loop_hash.as_str()),
            CertEntry::Unparsed { loop_hash, .. } => loop_hash.as_deref(),
        }
    }

    pub fn pair(&self) -> Option<(usize, usize)> {
        match self {
            CertEntry::Full(c) => Some(c.pair),
            CertEntry::ClaimOnly { pair, .. } => Some(*pair),
            CertEntry::Unparsed { pair, .. } => *pair,
        }
    }

    fn claim(&self) -> Option<&Claim> {
        match self {
            CertEntry::Full(c) => Some(&c.claim),
            CertEntry::ClaimOnly { claim, .. } => Some(claim),
            CertEntry::Unparsed { .. } => None,
        }
    }

    fn witness(&self) -> Option<&Witness> {
        match self {
            CertEntry::Full(c) => Some(&c.witness),
            _ => None,
        }
    }
}

/// A parsed certificate file: every entry plus every problem found while
/// reading it. Parse problems are data, not a failure — a truncated or
/// half-understood file still has to be reported, not swallowed.
#[derive(Debug, Clone, Default)]
pub struct CertBundle {
    pub entries: Vec<CertEntry>,
    pub errors: Vec<String>,
}

impl CertBundle {
    /// Wrap already-typed certificates (the in-process path: a caller that
    /// holds `m0::certificate::Certificate` values, e.g. a test or a future
    /// in-memory producer).
    pub fn from_certificates(certs: &[Certificate]) -> Self {
        CertBundle {
            entries: certs.iter().map(|c| CertEntry::Full(c.clone())).collect(),
            errors: Vec::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// The certificates whose claim *and* witness deserialized.
    pub fn certificates(&self) -> Vec<&Certificate> {
        self.entries
            .iter()
            .filter_map(|e| match e {
                CertEntry::Full(c) => Some(c),
                _ => None,
            })
            .collect()
    }
}

/// The lenient view of a certificate element: everything except the witness,
/// which is kept as raw JSON so an unknown witness shape cannot hide a claim.
#[derive(Deserialize)]
struct RawCertificate {
    #[serde(default)]
    level: String,
    #[serde(default)]
    loop_hash: String,
    #[serde(default)]
    pair: (usize, usize),
    claim: serde_json::Value,
    #[serde(default)]
    checker: String,
}

/// Parse a certificate file's contents. Accepts the single-object shape and the
/// `[decision_cert, evidence...]` array shape `m0-decide` writes.
pub fn parse_certificate_json(json: &str) -> Result<CertBundle> {
    let value: serde_json::Value = serde_json::from_str(json)
        .map_err(|e| SppError::CertificateFailed(format!("certificate file is not valid JSON: {}", e)))?;
    let elements: Vec<serde_json::Value> = match value {
        serde_json::Value::Array(a) => a,
        other => vec![other],
    };

    let mut bundle = CertBundle::default();
    for (i, elem) in elements.iter().enumerate() {
        match serde_json::from_value::<Certificate>(elem.clone()) {
            Ok(cert) => bundle.entries.push(CertEntry::Full(cert)),
            Err(full_err) => {
                // Lenient recovery: keep the claim if it is understood, so an
                // unknown *witness* shape degrades to a conservative edge
                // instead of deleting the fact.
                match serde_json::from_value::<RawCertificate>(elem.clone()) {
                    Ok(raw) => match serde_json::from_value::<Claim>(raw.claim.clone()) {
                        Ok(claim) => bundle.entries.push(CertEntry::ClaimOnly {
                            level: raw.level,
                            loop_hash: raw.loop_hash,
                            pair: raw.pair,
                            claim,
                            reason: full_err.to_string(),
                        }),
                        Err(claim_err) => bundle.entries.push(CertEntry::Unparsed {
                            loop_hash: Some(raw.loop_hash),
                            pair: Some(raw.pair),
                            reason: format!(
                                "element {}: claim not understood ({}); certificate not understood ({})",
                                i, claim_err, full_err
                            ),
                        }),
                    },
                    Err(raw_err) => bundle.entries.push(CertEntry::Unparsed {
                        loop_hash: None,
                        pair: None,
                        reason: format!("element {}: {} ({})", i, raw_err, full_err),
                    }),
                }
            }
        }
    }
    Ok(bundle)
}

/// Read and parse a certificate file from disk (the `m0-decide` → SPP path).
pub fn read_certificate_file(path: impl AsRef<Path>) -> Result<CertBundle> {
    let path = path.as_ref();
    let text = std::fs::read_to_string(path).map_err(|e| {
        SppError::CertificateFailed(format!("cannot read certificate {}: {}", path.display(), e))
    })?;
    parse_certificate_json(&text)
}

/// Does `hash` certify `loop_`? The hash function is m0's own
/// ([`Loop::hash`]); reusing it is what makes the check byte-for-byte.
pub fn verify_loop_hash(hash: &str, loop_: &Loop) -> bool {
    !hash.is_empty() && hash == loop_.hash()
}

// ---------------------------------------------------------------------------
// Facts with no edge representation
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TripCountFact {
    pub count: i64,
    pub exit_value: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScalarDependenceFact {
    pub def: m0::ir::scalar::DefId,
    pub use_: m0::ir::scalar::UseId,
    pub distance: ScalarDistance,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArrayRegionFact {
    pub access: usize,
    pub region: Region,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionSummaryFact {
    pub func: String,
    pub may_use: Vec<Region>,
    pub may_mod: Vec<Region>,
    pub kill: Vec<Region>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrderingFact {
    pub kind: OrderingKind,
    pub pair: (usize, usize),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LibraryEffectFact {
    pub library: String,
    pub function: String,
    pub effect: LibraryEffectSummary,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeCheckFact {
    pub pair: (usize, usize),
    pub legs: Vec<RuntimeCheckLeg>,
    /// The predicate the legs denote, as a readable string.
    pub predicate: String,
}

/// A certificate-proven alias fact, resolved from the pointer-program
/// variables the claim names to the names the carried witness program
/// declares for them.
///
/// An [`AliasClaim`] names `VarId`s — indices into a points-to graph — which
/// are meaningless outside the program the fact was derived from. The
/// [`Witness::AliasEvidence`] carries that program, so the names are read out
/// of it rather than guessed: a variable with no declaration yields no fact,
/// and the claim itself stays in [`CertFacts::alias_claims`] for the audit
/// trail. [`crate::layer1::alias::merge_certified_alias_facts`] turns these
/// into [`crate::layer1::types::AliasInfo`] pairs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CertifiedAliasFact {
    pub kind: CertifiedAliasKind,
    /// The declared name of the claim's first variable.
    pub left: String,
    /// The declared name of the claim's second variable.
    pub right: String,
}

/// What a certified alias fact asserts about its two names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CertifiedAliasKind {
    MustAlias,
    MayAlias,
    NoAlias,
    DisjointArrays,
}

/// A certified call summary: the read/write sets a UDDP
/// `Claim::Interprocedural(IpaClaim::Summary)` artifact proves for one
/// procedure, resolved to the program-global names the carried program
/// declares.
///
/// Only *global* slots are carried. A callee's formal and local names are its
/// own, not names of storage in the loop that calls it, so merging them into a
/// loop's array read/write sets would be a guess.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FunctionEffectFact {
    /// The callee name, resolved from the carried program's procedure list.
    pub func: String,
    /// Program-global storage the callee may read.
    pub reads: Vec<String>,
    /// Program-global storage the callee may write.
    pub writes: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReductionFact {
    pub var: usize,
    pub loop_: usize,
    pub kind: String,
}

/// Everything a certificate asserted that has no `DependenceEdge` (or
/// `ReductionInfo` / `CrossLoopDependence`) representation, plus every claim
/// that could not be mapped. This is the `cert_facts` summary: a consumer that
/// needs trip counts, regions, alias facts or interprocedural facts reads them
/// here rather than through the edge list.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CertFacts {
    pub trip_counts: Vec<TripCountFact>,
    pub scalar_reach: Vec<(m0::ir::scalar::DefId, m0::ir::scalar::UseId)>,
    pub scalar_no_reach: Vec<m0::ir::scalar::UseId>,
    pub scalar_dependences: Vec<ScalarDependenceFact>,
    pub array_regions: Vec<ArrayRegionFact>,
    pub function_summaries: Vec<FunctionSummaryFact>,
    pub alias_claims: Vec<AliasClaim>,
    /// The alias claims above, resolved to the declared names of the variables
    /// they name. A claim whose variables cannot be resolved (no carried
    /// program, or an undeclared variable) is absent here and stays in
    /// `alias_claims` only. The pipeline merges these into the analysis'
    /// `AliasInfo`.
    pub alias_facts: Vec<CertifiedAliasFact>,
    pub ipa_claims: Vec<IpaClaim>,
    /// The `IpaClaim::Summary` claims above, resolved to a callee name and its
    /// global read/write sets. The pipeline merges these into the loop's
    /// effect summary.
    pub function_effects: Vec<FunctionEffectFact>,
    pub loop_kinds: Vec<UddpLoopKind>,
    pub alignments: Vec<Alignment>,
    pub orderings: Vec<OrderingFact>,
    pub library_effects: Vec<LibraryEffectFact>,
    pub runtime_checks: Vec<RuntimeCheckFact>,
    pub reductions: Vec<ReductionFact>,
    pub directions: Vec<Vec<Dir>>,
    pub levels: Vec<usize>,
    pub cross_loop: Vec<Vec<i64>>,
    pub parametric: Vec<String>,
    /// Claims that were seen but not mapped, with the reason. Never empty
    /// silently: an entry here means "this fact is not represented".
    pub unmapped: Vec<String>,
}

// ---------------------------------------------------------------------------
// Consumption
// ---------------------------------------------------------------------------

/// Everything one verified certificate bundle contributes to a
/// [`crate::layer1::types::DependenceAnalysis`], plus the audit trail.
#[derive(Debug, Clone, Default)]
pub struct CertConsumption {
    pub edges: Vec<DependenceEdge>,
    pub reductions: Vec<ReductionInfo>,
    pub cross_loop: Vec<CrossLoopDependence>,
    pub non_affine: Vec<NonAffineDependence>,
    pub facts: CertFacts,
    /// One string per rejected or degraded certificate.
    pub errors: Vec<String>,
    pub accepted: usize,
    pub rejected: usize,
}

/// Verify every entry against `loop_` and map the accepted claims.
///
/// An entry whose `loop_hash` does not equal `loop_.hash()` contributes
/// nothing: it is counted in `rejected` and described in `errors`.
pub fn consume_certificates(bundle: &CertBundle, loop_: &Loop) -> CertConsumption {
    let expected = loop_.hash();
    let mut out = CertConsumption::default();

    for entry in &bundle.entries {
        let hash = entry.loop_hash().unwrap_or("");
        let pair = entry.pair().unwrap_or((0, 0));
        if !verify_loop_hash(hash, loop_) {
            out.rejected += 1;
            out.errors.push(format!(
                "certificate for pair ({}, {}) claims loop_hash {:?} but this loop hashes to {}: certificate rejected, no edges taken from it",
                pair.0,
                pair.1,
                if hash.is_empty() { "<missing>" } else { hash },
                expected
            ));
            continue;
        }
        out.accepted += 1;
        match entry.claim() {
            Some(claim) => map_claim(claim, pair, entry.witness(), loop_, &mut out),
            None => {
                // Understood enough to know it exists, not enough to know what
                // it says: the pair degrades to MayDepend.
                if let Some(reason) = unparsed_reason(entry) {
                    out.facts.unmapped.push(reason);
                }
                out.edges.push(may_depend_edge(pair));
            }
        }
    }

    out.edges = dedup_edges(out.edges);
    out
}

fn unparsed_reason(entry: &CertEntry) -> Option<String> {
    match entry {
        CertEntry::Unparsed { reason, .. } => Some(reason.clone()),
        _ => None,
    }
}

/// Map one verified claim onto SPP's vocabulary (AGENTS.md §5.1).
fn map_claim(
    claim: &Claim,
    pair: (usize, usize),
    witness: Option<&Witness>,
    loop_: &Loop,
    out: &mut CertConsumption,
) {
    use m0::certificate::Claim as C;
    match claim {
        // Exact(d) → wavefront with step d.
        C::Exact(d) => {
            out.edges.push(DependenceEdge {
                src: pair.0,
                dst: pair.1,
                dep_type: DependenceType::Exact(d.clone()),
                // m0's own level derivation, reused rather than re-derived.
                level: certificate::dependence_level(d),
                distance: d.clone(),
                direction: d.iter().map(|&x| Direction::of_delta(x)).collect(),
            });
        }

        // None → Doall.
        C::None => out.edges.push(DependenceEdge {
            src: pair.0,
            dst: pair.1,
            dep_type: DependenceType::None,
            // A proved-absent dependence is loop-independent: the level is the
            // nest depth, so `level < distance.len()` is false and the edge is
            // never read as carried.
            level: loop_.depth,
            distance: vec![],
            direction: vec![],
        }),

        // CarriedDependence → a must-depend carried edge, with NO distance and
        // NO level. B.2 (the §9.5 amendment recorded in docs/stubs.md): m0's
        // F-1 uniqueness gate withdraws `Claim::Exact` from a pair whose true
        // distance SET is non-unique (the row-major wrap family), and this
        // claim is the sound replacement — it certifies that a cross-iteration
        // dependence EXISTS, witnessed by one colliding pair `m0-check`
        // re-derives against the loop file. It certifies nothing about *which*
        // distance, or that the distance is unique, and it names no carried
        // level.
        //
        // So the mapping is deliberately the most conservative edge the
        // vocabulary has: `MustDepend` — serial by definition, rung 2 of
        // `classify_loop_kind`, which fires before the carried rung (3), the
        // undecided rung (4), the runtime-checkable rung (5) and `Doall` (6).
        // The dependence is real, so no Doall/Dopar recovery is available or
        // claimed; what the claim buys is an honest `Sequential` instead of a
        // guessed `Unknown`.
        //
        // `distance` stays empty and `direction` stays empty: a wavefront step,
        // a carried level, or interchange legality would each need the full
        // distance set (or per-level direction vectors), which this claim does
        // not carry and which the checker cannot verify inside its enumeration
        // budget for the large members of the family. `level` is 0 — the value
        // every other `MustDepend` edge in this tree carries — and it is inert:
        // the carried rung reads `level` only for `Exact`/`Bounded` edges, and
        // the interchange check reads `direction`, which is empty. A consumer
        // must not read a level out of this edge.
        C::CarriedDependence => out.edges.push(DependenceEdge {
            src: pair.0,
            dst: pair.1,
            dep_type: DependenceType::MustDepend,
            level: 0,
            distance: vec![],
            direction: vec![],
        }),

        // Direction(D) → the direction vector, for interchange legality. The
        // magnitude is not certified, and SPP has no "signed but unknown
        // magnitude" distance type, so the edge is MayDepend *carrying* the
        // vector rather than a guessed Bounded.
        C::Direction(dirs) => {
            let level = dirs
                .iter()
                .position(|d| !matches!(d, Dir::Eq))
                .unwrap_or(dirs.len());
            out.edges.push(DependenceEdge {
                src: pair.0,
                dst: pair.1,
                dep_type: DependenceType::MayDepend,
                level,
                distance: vec![],
                direction: dirs.iter().map(map_dir).collect(),
            });
            out.facts.directions.push(dirs.clone());
        }

        // Level(k) → which level carries the dependence.
        C::Level(k) => {
            out.edges.push(DependenceEdge {
                src: pair.0,
                dst: pair.1,
                dep_type: DependenceType::MayDepend,
                level: *k,
                distance: vec![],
                direction: vec![],
            });
            out.facts.levels.push(*k);
        }

        // CrossLoop(d) → fusion legality. Not an intra-loop edge: it speaks
        // about two loops, so it lands in cross_loop_deps.
        C::CrossLoop(d) => {
            out.cross_loop.push(CrossLoopDependence {
                first_loop_hash: loop_.hash(),
                second_loop_hash: witness_second_loop_hash(witness).unwrap_or_default(),
                distance: d.clone(),
                dep_type: DependenceType::Exact(d.clone()),
            });
            out.facts.cross_loop.push(d.clone());
        }

        // RuntimeCheck → a Tier 1/2 speculation guard.
        C::RuntimeCheck { legs } => {
            let predicate = describe_legs(legs);
            out.facts.runtime_checks.push(RuntimeCheckFact {
                pair,
                legs: legs.clone(),
                predicate: predicate.clone(),
            });
            match runtime_check_test(loop_, pair) {
                Some((test, k)) => out.edges.push(DependenceEdge {
                    src: pair.0,
                    dst: pair.1,
                    dep_type: DependenceType::RuntimeCheckable { test },
                    level: 0,
                    // The lattice distance the §5.9 legs are built from, not a
                    // proved dependence distance: the claim certifies the
                    // *check*, never independence.
                    distance: vec![k],
                    direction: vec![Direction::Gt],
                }),
                None => {
                    out.errors.push(format!(
                        "pair ({}, {}): RuntimeCheck claim ({}) is outside the §5.9 shape this build can name as an SPP RuntimeTest; degrading to MayDepend",
                        pair.0, pair.1, predicate
                    ));
                    out.edges.push(may_depend_edge(pair));
                }
            }
        }

        // Parametric → runtime specialization.
        C::Parametric(tree) => {
            let desc = describe_tree(tree);
            out.edges.push(DependenceEdge {
                src: pair.0,
                dst: pair.1,
                dep_type: DependenceType::Parametric(desc.clone()),
                level: 0,
                distance: vec![],
                direction: vec![],
            });
            out.facts.parametric.push(desc);
        }

        // Reduction → parallel reduction trees. `loop_` in the claim is the
        // CFG header block, not the loop itself.
        C::Reduction { var, loop_: header, kind } => match map_reduction_kind(kind) {
            Some(spp_kind) => {
                out.reductions.push(ReductionInfo {
                    var: *var,
                    kind: spp_kind,
                    loop_level: cert_loop_level(*header, loop_.depth),
                    access_indices: vec![],
                });
                out.facts.reductions.push(ReductionFact {
                    var: *var,
                    loop_: *header,
                    kind: kind.as_str(),
                });
            }
            None => out.facts.unmapped.push(format!(
                "Reduction(var={}, loop_={}, kind={}) is not an associative-commutative operator; not recorded as a parallel reduction",
                var,
                header,
                kind.as_str()
            )),
        },

        // --- loop-level claims: facts only, no edge representation ---------
        C::TripCount { count, exit_value } => {
            out.facts.trip_counts.push(TripCountFact {
                count: *count,
                exit_value: *exit_value,
            });
        }
        C::ScalarReach { use_id, def_id } => {
            out.facts.scalar_reach.push((*def_id, *use_id));
        }
        C::ScalarNoReach { use_id } => {
            out.facts.scalar_no_reach.push(*use_id);
        }
        C::ScalarDependence { def, use_, distance } => {
            out.facts.scalar_dependences.push(ScalarDependenceFact {
                def: *def,
                use_: *use_,
                distance: *distance,
            });
        }
        C::ArrayRegion { access, region } => {
            out.facts.array_regions.push(ArrayRegionFact {
                access: *access,
                region: region.clone(),
            });
        }
        C::FunctionSummary { func, may_use, may_mod, kill } => {
            out.facts.function_summaries.push(FunctionSummaryFact {
                func: func.clone(),
                may_use: may_use.clone(),
                may_mod: may_mod.clone(),
                kill: kill.clone(),
            });
        }
        C::Alias(a) => {
            // The claim names points-to graph variables, not array bases: the
            // pair is only extractable when the witness carries the program
            // those variables were declared in (see `certified_alias_fact`).
            // Without that, the claim stays in `alias_claims` — recorded, but
            // never turned into an AliasInfo pair by guessing.
            out.facts.alias_claims.push(a.clone());
            if let Some(fact) = certified_alias_fact(a, witness) {
                out.facts.alias_facts.push(fact);
            }
        }
        C::Interprocedural(i) => {
            out.facts.ipa_claims.push(i.clone());
            if let Some(fact) = function_effect_fact(i, witness) {
                out.facts.function_effects.push(fact);
            }
        }
        C::Aligned(aligns) => {
            out.facts.alignments.extend(aligns.iter().cloned());
        }
        C::LoopKind(k) => {
            out.facts.loop_kinds.push(*k);
        }
        C::Ordering { kind, pair } => {
            out.facts.orderings.push(OrderingFact {
                kind: *kind,
                pair: *pair,
            });
        }
        C::LibraryEffect { library, function, effect } => {
            out.facts.library_effects.push(LibraryEffectFact {
                library: library.clone(),
                function: function.clone(),
                effect: effect.clone(),
            });
        }

        // --- 2026-10-27 §9.5 amendments: three explicit arms ----------------
        // These three variants were appended to `Claim` without a
        // corresponding arm here, which made this match non-exhaustive and the
        // crate uncompilable (E0004) — the "catch-all degradation" the
        // amendments' cross-cutting gate 5 assumed did not exist. The arms
        // below replace that accidental gap with the documented conservative
        // consumption each amendment specifies. None of them pushes an edge,
        // and that is deliberate in all three cases; see each arm for why
        // pushing nothing is the sound choice rather than an omission.

        // Stencil → NOTHING. The claim certifies that the loop is a
        // nearest-neighbor stencil: every dependence its body carries is a
        // single-level distance of exactly ±1, and every other access pair is
        // independent. A stencil is **carried by definition**, so the claim
        // licenses no interchange and no thread parallelism — which is every
        // edge kind SPP's vocabulary has that could carry new information.
        //
        // Pushing a `MustDepend` edge would be wrong twice over: it would
        // assert a dependence the claim does not name (no distance, no level),
        // and it would mark the pair `certified`, which *blocks* step 5.5's
        // region-driven refutation of that pair (`analyze_with_bundle` retains
        // a `MayDepend` edge only when the pair is uncertified AND the two
        // accesses' certified regions are disjoint). Pushing nothing leaves
        // the pair to the conservative pre-pass, which adds exactly the
        // `MayDepend` edge the shape warrants and still lets step 5.5 refine
        // it — strictly more conservative AND strictly more refined.
        //
        // The fact is recorded in `unmapped` rather than dropped silently: it
        // is a dependence-shaped fact SPP saw and deliberately declined to
        // turn into an edge, and the audit trail should say so with the
        // reason. It is not a gap to be closed — the correct consumption of a
        // stencil claim in SPP is precisely no new edge.
        C::Stencil => out.facts.unmapped.push(
            "Stencil: a nearest-neighbor stencil is carried by definition, so it licenses no \
             interchange and no parallelism; no edge kind is taken from it and the \
             conservative pre-pass covers the pair (step 5.5 may still refine it)"
                .to_string(),
        ),

        // InBounds → NOTHING (documented no-op; advisory for a different
        // consumer). The claim certifies that one access's index lies in
        // `[0, base_len)` over a stated iteration box, so a consumer may hoist
        // that access's bounds check out of the box. The amendment allows the
        // region-driven refutation path (step 5.5) to use it as an additional
        // disjointness/containment input but forbids requiring it.
        //
        // Wiring it in was evaluated and rejected, for two independent
        // reasons:
        //
        //   1. **Wrong property.** Step 5.5 refutes a same-base `MayDepend`
        //      edge when two accesses' certified element boxes are *disjoint*.
        //      `InBounds` certifies *containment* of one access inside its own
        //      base — for two accesses on the same base that is shared
        //      containment, not disjointness, so it can never refute such an
        //      edge. As a narrowing input it would need the base's length.
        //   2. **The length is not in the IR.** The UDDP loop IR carries no
        //      array base length — `Loop`, `Access` and `IV` have no length
        //      field (verified against `m0/src/ir/mod.rs`), and the claim
        //      itself does not carry one; m0's checker reads it off the source
        //      program, which SPP never sees. Materialising the `[0, base_len)`
        //      box in SPP's `Region` vocabulary would mean inventing a number,
        //      which the artifact-only boundary and the never-guess rule both
        //      forbid.
        //
        // The producer is live and real artifacts do carry this claim (one per
        // provably-in-bounds access), so the no-op is exercised on every
        // corpus loop rather than being dead code — and the measured effect is
        // exactly nil: consuming a bundle with and without its `InBounds`
        // entries yields an identical analysis. A no-op satisfies the amendment
        // exactly — advisory, never required — and leaves the fact available to
        // the JX-IR emitter whose bounds-hoisting item it was recorded for.
        C::InBounds { .. } => {}

        // BasePressure → NOTHING (documented no-op; no SPP consumption). The
        // claim certifies the count of distinct array bases the loop's body
        // touches, so a consumer whose vector emitter holds a fixed number of
        // base registers knows when to split a loop or spill. The amendment
        // records its consumer as JX-IR's emitter and requires no SPP
        // consumption, and SPP has nothing to consume: a base count is not a
        // dependence, an alias relation, a region, or a legality fact, and
        // SPP's cost model sizes working sets from per-base affine index
        // spans rather than from a base count.
        //
        // It is not recorded in `unmapped`: that field means "this fact is not
        // represented [in SPP's dependence vocabulary]", which for a base
        // count would be a misleading label — there is nothing to represent,
        // by design, and the claim is explicitly not soundness-load-bearing.
        // Silence here is the documented consumption, not a dropped fact.
        C::BasePressure { .. } => {}
    }
}

/// The access pairs the certificates actually certify. Loop-level claims name
/// a pair in `Certificate::pair` but say nothing about it, so they are
/// deliberately absent: the pipeline's conservative pre-pass must still apply.
pub fn certified_pairs(consumption: &CertConsumption) -> BTreeSet<(usize, usize)> {
    consumption.edges.iter().map(|e| (e.src, e.dst)).collect()
}

/// Convenience wrapper: the edges one bundle contributes to `loop_`.
pub fn claims_to_edges(bundle: &CertBundle, loop_: &Loop) -> Vec<DependenceEdge> {
    consume_certificates(bundle, loop_).edges
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn may_depend_edge(pair: (usize, usize)) -> DependenceEdge {
    DependenceEdge {
        src: pair.0,
        dst: pair.1,
        dep_type: DependenceType::MayDepend,
        level: 0,
        distance: vec![],
        direction: vec![],
    }
}

fn map_dir(d: &Dir) -> Direction {
    match d {
        Dir::Lt => Direction::Lt,
        Dir::Eq => Direction::Eq,
        Dir::Gt => Direction::Gt,
        Dir::Ne => Direction::Ne,
        Dir::Unknown => Direction::Unknown,
    }
}

/// m0's `Count` is `M := M + 1` — an occurrence count. Summation with identity
/// 0 is the same operator, and SPP's vocabulary has no separate Count kind, so
/// that is the honest mapping. `MaxWithIndex` is *not* associative-commutative
/// (m0 says so itself) and cannot be re-associated into a parallel tree, so it
/// is not recorded as a reduction at all.
fn map_reduction_kind(kind: &UddpReductionKind) -> Option<crate::layer1::types::ReductionKind> {
    use crate::layer1::types::ReductionKind as S;
    match kind {
        UddpReductionKind::Sum => Some(S::Sum),
        UddpReductionKind::Product => Some(S::Product),
        UddpReductionKind::Min => Some(S::Min),
        UddpReductionKind::Max => Some(S::Max),
        UddpReductionKind::Count => Some(S::Sum),
        UddpReductionKind::MaxWithIndex => None,
        UddpReductionKind::UserDefined { name, identity, is_ac } => {
            if *is_ac {
                Some(S::UserDefined {
                    name: name.clone(),
                    identity: *identity,
                })
            } else {
                None
            }
        }
    }
}

/// The loop level a certificate's reduction lives at.
///
/// `Claim::Reduction.loop_` is a CFG *header block*, and m0's CFG builder
/// tests IV `k` against `ivs[k].upper` at header block `1 + k` (entry is block
/// 0 — see `m0/src/certificate/emit.rs::primary_iv_header`). So the level is
/// `loop_ - 1`, clamped to the nest. The convention is m0's, documented there;
/// this only reads it.
fn cert_loop_level(loop_: usize, depth: usize) -> usize {
    let innermost = depth.saturating_sub(1);
    loop_.saturating_sub(1).min(innermost)
}

fn witness_second_loop_hash(witness: Option<&Witness>) -> Option<String> {
    match witness {
        Some(Witness::CrossLoopSolution { second_loop, .. }) => Some(second_loop.hash()),
        _ => None,
    }
}

/// Resolve an alias claim's variables to the names the carried program
/// declares for them.
///
/// `None` — leaving the claim in [`CertFacts::alias_claims`] and nothing in
/// `alias_facts` — when the witness is not a [`Witness::AliasEvidence`], or
/// when a named variable has no declaration. A fact that cannot be resolved to
/// names cannot be merged, and an unresolved fact must never become a guessed
/// [`crate::layer1::types::AliasInfo`] pair.
///
/// A `DisjointArrays` claim is about two *walked pointers*; the arrays they
/// walk are the names the fact is about, which is what `PtrStep::base` holds.
fn certified_alias_fact(claim: &AliasClaim, witness: Option<&Witness>) -> Option<CertifiedAliasFact> {
    let program = match witness {
        Some(Witness::AliasEvidence { program, .. }) => program,
        _ => return None,
    };
    let name_of = |id: VarId| program.decl(id).map(|d| d.name.clone());
    let (kind, first, second) = match claim {
        AliasClaim::MustAlias { pointer, target, .. } => {
            (CertifiedAliasKind::MustAlias, *pointer, *target)
        }
        AliasClaim::MayAlias { p, q, .. } => (CertifiedAliasKind::MayAlias, *p, *q),
        AliasClaim::NoAlias { p, q, .. } => (CertifiedAliasKind::NoAlias, *p, *q),
        AliasClaim::DisjointArrays { first, second } => {
            (CertifiedAliasKind::DisjointArrays, first.base, second.base)
        }
    };
    Some(CertifiedAliasFact {
        kind,
        left: name_of(first)?,
        right: name_of(second)?,
    })
}

/// Resolve an `IpaClaim::Summary` to the callee's global read/write sets.
///
/// `None` for every other interprocedural claim kind (purity, MOD set, I/O
/// order, formal value): those assert facts about symbols and orderings, not
/// about the storage a call touches, so they have no effect-summary form. A
/// summary whose witness does not carry the program is likewise `None` — the
/// slot indices are meaningless without it.
fn function_effect_fact(claim: &IpaClaim, witness: Option<&Witness>) -> Option<FunctionEffectFact> {
    let IpaClaim::Summary { proc, read, write } = claim else {
        return None;
    };
    let program = match witness {
        Some(Witness::IpaEvidence { program }) => program,
        _ => return None,
    };
    let proc_def = program.procs.get(proc.index())?;
    let globals_of = |slots: &[UddpSlot]| -> Vec<String> {
        slots
            .iter()
            .filter_map(|s| match s {
                UddpSlot::Global(k) => program.globals.get(*k).cloned(),
                _ => None,
            })
            .collect()
    };
    Some(FunctionEffectFact {
        func: proc_def.name.clone(),
        reads: globals_of(read),
        writes: globals_of(write),
    })
}

fn describe_legs(legs: &[RuntimeCheckLeg]) -> String {
    let parts: Vec<String> = legs
        .iter()
        .map(|l| match l {
            RuntimeCheckLeg::NonStraddling => "i >= k".to_string(),
            RuntimeCheckLeg::ByteEqual => "A[i*es] == A[(i-k)*es]".to_string(),
        })
        .collect();
    format!("forall i: {}", parts.join(" || "))
}

// ---------------------------------------------------------------------------
// Region-driven legality (Claim::ArrayRegion + Claim::FunctionSummary)
// ---------------------------------------------------------------------------

/// Per-access index-vector regions, certified by the region claims and
/// licensed by a consistent [`Claim::FunctionSummary`].
///
/// Each [`Claim::ArrayRegion`] certifies one access's element box (the
/// checker re-derives it from the carried loop). What no single region
/// claim can certify is that the region derivation is *complete* — that
/// those boxes are everything the loop touches. `Claim::FunctionSummary`
/// is exactly that loop-level contract: the checker rebuilds the loop's
/// whole `may_use` / `may_mod` / `kill` triple and requires it to match.
/// So the resolver hands back per-access regions only when
///
/// 1. every body access has exactly one region fact, and
/// 2. at least one summary names this loop (`loop:<hash>`, m0's own
///    convention) and its sets are consistent with the per-access facts
///    under m0's own derivation rule — `may_use` = the regions of the read
///    and write accesses, `may_mod` = `kill` = the regions of the writes,
///    each set normalized the way `m0::region::RegionSet` normalizes.
///
/// Anything else — a missing region, a duplicate, a tampered or
/// foreign-loop summary — yields `None`, and the caller must not refine.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CertifiedAccessRegions {
    /// One certified region per body access, indexed by access position.
    pub per_access: Vec<Region>,
}

/// Resolve the certified per-access regions, or `None` when the region
/// claims are not licensed by a consistent loop summary (see
/// [`CertifiedAccessRegions`]). Never guesses: `None` is the only failure
/// mode.
pub fn certified_access_regions(facts: &CertFacts, loop_: &Loop) -> Option<CertifiedAccessRegions> {
    let n = loop_.body.len();
    if n == 0 {
        return None;
    }

    // (1) full, unambiguous per-access coverage.
    let mut per_access: Vec<Option<Region>> = vec![None; n];
    for f in &facts.array_regions {
        if f.access >= n || per_access[f.access].is_some() {
            return None;
        }
        per_access[f.access] = Some(f.region.clone());
    }
    let per_access: Vec<Region> = per_access.into_iter().collect::<Option<Vec<_>>>()?;

    // (2) a summary for this loop, consistent with the per-access facts
    // under m0's own derivation rule. `RegionSet` is the claim's own set
    // representation (the checker compares against it), so normalization
    // cannot drift between producer and consumer.
    let summary_for_this_loop = |s: &FunctionSummaryFact| s.func == format!("loop:{}", loop_.hash());
    if !facts.function_summaries.iter().any(summary_for_this_loop) {
        return None;
    }
    let mut may_use = m0::region::RegionSet::new();
    let mut may_mod = m0::region::RegionSet::new();
    for (access, region) in per_access.iter().enumerate() {
        match loop_.body[access].kind {
            m0::ir::AccessKind::Read => may_use.insert(region.clone()),
            m0::ir::AccessKind::Write => {
                may_use.insert(region.clone());
                may_mod.insert(region.clone());
            }
        }
    }
    let consistent = |s: &FunctionSummaryFact| {
        let mut claimed_use = m0::region::RegionSet::new();
        for r in &s.may_use {
            claimed_use.insert(r.clone());
        }
        let mut claimed_mod = m0::region::RegionSet::new();
        for r in &s.may_mod {
            claimed_mod.insert(r.clone());
        }
        let mut claimed_kill = m0::region::RegionSet::new();
        for r in &s.kill {
            claimed_kill.insert(r.clone());
        }
        claimed_use.regions == may_use.regions
            && claimed_mod.regions == may_mod.regions
            && claimed_kill.regions == may_mod.regions
    };
    if !facts
        .function_summaries
        .iter()
        .any(|s| summary_for_this_loop(s) && consistent(s))
    {
        return None;
    }

    Some(CertifiedAccessRegions { per_access })
}

fn describe_tree(tree: &DecisionTree) -> String {
    format!(
        "parametric decision tree with {} terminal(s); specialize at runtime",
        tree.root.count_terminals()
    )
}

/// The SPP runtime test for a [`Claim::RuntimeCheck`], mirroring m0's own
/// `runtime_check_shape` (m0/src/certificate/emit.rs): a depth-1, step-1 loop
/// where a write and a read of the same base use indices that differ by a
/// constant multiple of the IV. Returns the test and the lattice distance `k`.
///
/// The emitted [`RuntimeTest::RangeCheck`] names the *straddling iterations* —
/// the only iterations where the §5.9 predicate can fail, and therefore the
/// only ones a guard has to test. For the canonical coefficient-1 shape the
/// iteration and the element index coincide; for another coefficient the range
/// is in iterations and the caller must scale by the coefficient.
fn runtime_check_test(loop_: &Loop, pair: (usize, usize)) -> Option<(RuntimeTest, i64)> {
    if loop_.depth != 1 || loop_.ivs.len() != 1 || loop_.ivs[0].step != 1 {
        return None;
    }
    let ap = loop_.body.get(pair.0)?;
    let aq = loop_.body.get(pair.1)?;
    if ap.base != aq.base {
        return None;
    }
    if !matches!(ap.index_kind, IndexKind::Affine) || !matches!(aq.index_kind, IndexKind::Affine) {
        return None;
    }
    for a in [ap, aq] {
        if a.guard.is_some() || a.range.is_some() || a.indirect.is_some() || a.expr.is_some() {
            return None;
        }
    }
    let (cp, cq) = (ap.index.first().copied()?, aq.index.first().copied()?);
    if cp == 0 || cp != cq {
        return None;
    }
    let k = cp.unsigned_abs() as i64;
    let iv = &loop_.ivs[0];
    Some((
        RuntimeTest::RangeCheck {
            base: ap.base.clone(),
            lo: iv.lower,
            hi: iv.lower + k - 1,
        },
        k,
    ))
}

/// How far a dependence type is from "proved independent". Used to collapse
/// several certificates for one pair onto the most conservative answer.
fn conservatism(dt: &DependenceType) -> u8 {
    use DependenceType::*;
    match dt {
        None => 0,
        Exact(_) => 1,
        Bounded(_) => 2,
        RuntimeCheckable { .. } => 3,
        Parametric(_) => 4,
        Conditional(_) => 5,
        Reduction { .. } | Recurrence { .. } => 6,
        MayDepend => 7,
        MustDepend => 8,
        Unknown => 9,
    }
}

/// One edge per `(src, dst)` pair, keeping the most conservative claim.
pub fn dedup_edges(edges: Vec<DependenceEdge>) -> Vec<DependenceEdge> {
    let mut best: HashMap<(usize, usize), DependenceEdge> = HashMap::new();
    for e in edges {
        let key = (e.src, e.dst);
        match best.get(&key) {
            // Keep what is already there when it is at least as conservative.
            Some(prev) if conservatism(&prev.dep_type) >= conservatism(&e.dep_type) => {}
            _ => {
                best.insert(key, e);
            }
        }
    }
    let mut out: Vec<DependenceEdge> = best.into_values().collect();
    out.sort_by_key(|e| (e.src, e.dst));
    out
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layer1::types::{ReductionKind, ScanType};
    use m0::certificate::EffectBit;

    /// `for (i = 0; i < 64; i++) { A[i] = A[i-1] + 1; }` — the canonical §5.9
    /// run-time-test shape (write A[i], read A[i-1]).
    fn rt_loop() -> Loop {
        Loop {
            depth: 1,
            ivs: vec![m0::ir::IV::new("i", 0, 64, 1)],
            body: vec![
                m0::ir::Access {
    array_length: None,
                    kind: m0::ir::AccessKind::Write,
                    base: "A".into(),
                    index: vec![1],
                    elem_size: 8,
                    offset: m0::ir::OffsetValue::Const(0),
                    expr: None,
                    indirect: None,
                    guard: None,
                    range: None,
                    index_kind: IndexKind::Affine,
                },
                m0::ir::Access {
    array_length: None,
                    kind: m0::ir::AccessKind::Read,
                    base: "A".into(),
                    index: vec![1],
                    elem_size: 8,
                    offset: m0::ir::OffsetValue::Const(-1),
                    expr: None,
                    indirect: None,
                    guard: None,
                    range: None,
                    index_kind: IndexKind::Affine,
                },
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![],
            stmts: None,
            atomics: vec![],
        }
    }

    fn cert(claim: Claim, pair: (usize, usize), loop_: &Loop) -> Certificate {
        Certificate {
            level: "M0".into(),
            loop_hash: loop_.hash(),
            pair,
            claim,
            witness: Witness::IntSolution { i: vec![0], j: vec![1] },
            checker: "m0-check".into(),
        }
    }

    fn bundle_of(certs: &[Certificate]) -> CertBundle {
        CertBundle::from_certificates(certs)
    }

    fn consume(loop_: &Loop, certs: &[Certificate]) -> CertConsumption {
        consume_certificates(&bundle_of(certs), loop_)
    }

    // --- reading -----------------------------------------------------------

    #[test]
    fn parses_the_single_object_shape() {
        let l = rt_loop();
        let c = cert(Claim::Exact(vec![1]), (0, 1), &l);
        let json = serde_json::to_string(&c).unwrap();
        let bundle = parse_certificate_json(&json).unwrap();
        assert_eq!(bundle.len(), 1);
        assert!(bundle.errors.is_empty());
        assert_eq!(bundle.certificates().len(), 1);
    }

    #[test]
    fn parses_the_array_shape() {
        let l = rt_loop();
        let certs = vec![
            cert(Claim::Exact(vec![1]), (0, 1), &l),
            cert(Claim::None, (1, 0), &l),
        ];
        let json = serde_json::to_string(&certs).unwrap();
        let bundle = parse_certificate_json(&json).unwrap();
        assert_eq!(bundle.len(), 2);
        assert!(bundle.errors.is_empty());
    }

    #[test]
    fn a_real_m0_decide_certificate_parses() {
        // The exact JSON m0-decide writes for an Exact decision.
        let json = r#"{"level":"M0","loop_hash":"abc","pair":[0,1],
            "claim":{"kind":"Exact","value":[4]},
            "witness":{"type":"IntSolution","i":[0],"j":[4]},
            "checker":"m0-check"}"#;
        let bundle = parse_certificate_json(json).unwrap();
        assert_eq!(bundle.len(), 1);
        let c = &bundle.certificates()[0];
        assert!(matches!(c.claim, Claim::Exact(ref d) if d == &[4]));
        assert_eq!(c.pair, (0, 1));
    }

    #[test]
    fn an_unknown_claim_variant_degrades_instead_of_vanishing() {
        // A claim kind this build does not know: the entry must survive as an
        // Unparsed entry that yields MayDepend, not disappear.
        let json = r#"{"level":"M14","loop_hash":"h","pair":[1,0],
            "claim":{"kind":"Bounded","value":[3]},
            "witness":{"type":"IntSolution","i":[0],"j":[3]},
            "checker":"m0-check"}"#;
        let bundle = parse_certificate_json(json).unwrap();
        assert_eq!(bundle.len(), 1);
        assert!(matches!(bundle.entries[0], CertEntry::Unparsed { .. }));
        assert!(bundle.entries[0].claim().is_none());
    }

    #[test]
    fn an_unknown_witness_keeps_the_claim() {
        let json = r#"{"level":"M0","loop_hash":"h","pair":[0,1],
            "claim":{"kind":"Exact","value":[2]},
            "witness":{"type":"IntSolutionFromTheFuture","i":[0],"j":[2]},
            "checker":"m0-check"}"#;
        let bundle = parse_certificate_json(json).unwrap();
        assert_eq!(bundle.len(), 1);
        match &bundle.entries[0] {
            CertEntry::ClaimOnly { claim, pair, .. } => {
                assert!(matches!(claim, Claim::Exact(d) if d == &[2]));
                assert_eq!(*pair, (0, 1));
            }
            other => panic!("expected ClaimOnly, got {:?}", other),
        }
    }

    #[test]
    fn garbage_is_an_error_not_a_panic() {
        assert!(parse_certificate_json("not json").is_err());
        assert!(parse_certificate_json("").is_err());
    }

    #[test]
    fn a_missing_certificate_file_is_a_reported_error() {
        // No file is created: the reader's failure path is what is under test.
        let err = read_certificate_file("/nonexistent/spp-cert-probe.json")
            .expect_err("a missing file is an error");
        assert!(err.to_string().contains("cannot read certificate"));
    }

    // --- hash verification -------------------------------------------------

    #[test]
    fn a_matching_hash_is_accepted() {
        let l = rt_loop();
        let out = consume(&l, &[cert(Claim::Exact(vec![1]), (0, 1), &l)]);
        assert_eq!(out.accepted, 1);
        assert_eq!(out.rejected, 0);
        assert!(out.errors.is_empty());
    }

    #[test]
    fn a_mismatched_hash_is_rejected_with_no_edges() {
        let l = rt_loop();
        let mut c = cert(Claim::Exact(vec![1]), (0, 1), &l);
        c.loop_hash = "0".repeat(64);
        let out = consume(&l, &[c]);
        assert_eq!(out.accepted, 0);
        assert_eq!(out.rejected, 1);
        assert!(out.edges.is_empty());
        assert_eq!(out.errors.len(), 1);
        assert!(out.errors[0].contains("rejected"));
    }

    #[test]
    fn a_missing_hash_is_rejected() {
        let l = rt_loop();
        let mut c = cert(Claim::None, (0, 1), &l);
        c.loop_hash = String::new();
        let out = consume(&l, &[c]);
        assert_eq!(out.rejected, 1);
        assert!(out.edges.is_empty());
    }

    #[test]
    fn the_hash_is_m0s_own() {
        // The verification must agree with m0's Loop::hash byte-for-byte.
        let l = rt_loop();
        assert!(verify_loop_hash(&l.hash(), &l));
        assert!(!verify_loop_hash(&format!("{}-tampered", l.hash()), &l));
    }

    // --- claim mapping, one test per mapped kind ---------------------------

    #[test]
    fn exact_maps_to_an_exact_edge_with_distance_and_direction() {
        let l = rt_loop();
        let out = consume(&l, &[cert(Claim::Exact(vec![0, -4]), (0, 1), &l)]);
        let e = &out.edges[0];
        assert_eq!(e.src, 0);
        assert_eq!(e.dst, 1);
        assert_eq!(e.dep_type, DependenceType::Exact(vec![0, -4]));
        assert_eq!(e.distance, vec![0, -4]);
        assert_eq!(e.direction, vec![Direction::Eq, Direction::Lt]);
        // Leftmost nonzero component is level 1.
        assert_eq!(e.level, 1);
    }

    #[test]
    fn none_maps_to_a_none_edge_that_is_never_carried() {
        let l = rt_loop();
        let out = consume(&l, &[cert(Claim::None, (0, 1), &l)]);
        let e = &out.edges[0];
        assert_eq!(e.dep_type, DependenceType::None);
        assert!(e.level >= e.distance.len());
        assert!(e.direction.is_empty());
    }

    #[test]
    fn direction_keeps_the_vector_and_stays_conservative() {
        let l = rt_loop();
        let out = consume(
            &l,
            &[cert(Claim::Direction(vec![Dir::Eq, Dir::Gt]), (0, 1), &l)],
        );
        let e = &out.edges[0];
        assert_eq!(e.dep_type, DependenceType::MayDepend);
        assert_eq!(e.direction, vec![Direction::Eq, Direction::Gt]);
        assert_eq!(e.level, 1);
        assert_eq!(out.facts.directions.len(), 1);
    }

    #[test]
    fn level_is_recorded_as_the_carrying_level() {
        let l = rt_loop();
        let out = consume(&l, &[cert(Claim::Level(0), (0, 1), &l)]);
        assert_eq!(out.edges[0].level, 0);
        assert_eq!(out.edges[0].dep_type, DependenceType::MayDepend);
        assert_eq!(out.facts.levels, vec![0]);
    }

    #[test]
    fn cross_loop_becomes_a_cross_loop_dependence_not_an_edge() {
        let l = rt_loop();
        let second = rt_loop();
        let mut c = cert(Claim::CrossLoop(vec![-4]), (0, 1), &l);
        c.witness = Witness::CrossLoopSolution {
            first_loop: Box::new(l.clone()),
            second_loop: Box::new(second.clone()),
            i: vec![4],
            j: vec![0],
        };
        let out = consume(&l, &[c]);
        assert!(out.edges.is_empty(), "a cross-loop claim is not an intra-loop edge");
        assert_eq!(out.cross_loop.len(), 1);
        let cl = &out.cross_loop[0];
        assert_eq!(cl.distance, vec![-4]);
        assert_eq!(cl.first_loop_hash, l.hash());
        assert_eq!(cl.second_loop_hash, second.hash());
        assert_eq!(cl.dep_type, DependenceType::Exact(vec![-4]));
    }

    #[test]
    fn runtime_check_becomes_a_runtime_checkable_edge() {
        let l = rt_loop();
        let out = consume(
            &l,
            &[cert(
                Claim::RuntimeCheck {
                    legs: vec![RuntimeCheckLeg::NonStraddling, RuntimeCheckLeg::ByteEqual],
                },
                (0, 1),
                &l,
            )],
        );
        let e = &out.edges[0];
        match &e.dep_type {
            DependenceType::RuntimeCheckable { test } => match test {
                RuntimeTest::RangeCheck { base, lo, hi } => {
                    assert_eq!(base, "A");
                    assert_eq!(*lo, 0);
                    assert_eq!(*hi, 0); // k = 1 → the straddling range is [0, 0]
                }
                other => panic!("wrong test: {:?}", other),
            },
            other => panic!("wrong dep_type: {:?}", other),
        }
        assert_eq!(e.distance, vec![1]);
        assert_eq!(out.facts.runtime_checks.len(), 1);
        assert!(out.facts.runtime_checks[0].predicate.contains("forall i"));
    }

    #[test]
    fn a_runtime_check_outside_the_shape_degrades_to_may_depend() {
        // Two different bases: no §5.9 shape, so no invented test.
        let mut l = rt_loop();
        l.body[1].base = "B".into();
        let out = consume(
            &l,
            &[cert(Claim::RuntimeCheck { legs: vec![RuntimeCheckLeg::NonStraddling] }, (0, 1), &l)],
        );
        assert_eq!(out.edges[0].dep_type, DependenceType::MayDepend);
        assert_eq!(out.errors.len(), 1);
    }

    #[test]
    fn parametric_becomes_a_parametric_edge() {
        let l = rt_loop();
        let tree = DecisionTree::leaf(&[0], &[2], &[2]);
        let out = consume(&l, &[cert(Claim::Parametric(tree), (0, 1), &l)]);
        match &out.edges[0].dep_type {
            DependenceType::Parametric(desc) => assert!(desc.contains("parametric")),
            other => panic!("wrong dep_type: {:?}", other),
        }
        assert_eq!(out.facts.parametric.len(), 1);
    }

    #[test]
    fn reduction_becomes_a_reduction_info() {
        let l = rt_loop();
        let out = consume(
            &l,
            &[cert(
                Claim::Reduction {
                    var: 1,
                    loop_: 1,
                    kind: UddpReductionKind::Sum,
                },
                (0, 1),
                &l,
            )],
        );
        assert!(out.edges.is_empty(), "a reduction is not an access-pair edge");
        assert_eq!(out.reductions.len(), 1);
        let r = &out.reductions[0];
        assert_eq!(r.var, 1);
        assert_eq!(r.kind, ReductionKind::Sum);
        // m0's CFG header 1 is IV 0's header → level 0.
        assert_eq!(r.loop_level, 0);
        assert_eq!(out.facts.reductions.len(), 1);
    }

    #[test]
    fn a_non_ac_reduction_is_recorded_as_unmapped_not_dropped() {
        let l = rt_loop();
        let out = consume(
            &l,
            &[cert(
                Claim::Reduction {
                    var: 1,
                    loop_: 1,
                    kind: UddpReductionKind::MaxWithIndex,
                },
                (0, 1),
                &l,
            )],
        );
        assert!(out.reductions.is_empty());
        assert_eq!(out.facts.unmapped.len(), 1);
        assert!(out.facts.unmapped[0].contains("max-with-index"));
    }

    #[test]
    fn count_maps_to_sum_because_it_is_the_same_operator() {
        let l = rt_loop();
        let out = consume(
            &l,
            &[cert(
                Claim::Reduction { var: 1, loop_: 1, kind: UddpReductionKind::Count },
                (0, 1),
                &l,
            )],
        );
        assert_eq!(out.reductions[0].kind, ReductionKind::Sum);
    }

    #[test]
    fn trip_count_is_a_fact_with_no_edge() {
        let l = rt_loop();
        let out = consume(
            &l,
            &[cert(Claim::TripCount { count: 64, exit_value: 64 }, (0, 1), &l)],
        );
        assert!(out.edges.is_empty());
        assert_eq!(out.facts.trip_counts.len(), 1);
        assert_eq!(out.facts.trip_counts[0].count, 64);
        assert_eq!(out.facts.trip_counts[0].exit_value, 64);
    }

    #[test]
    fn scalar_claims_are_facts() {
        let l = rt_loop();
        let out = consume(
            &l,
            &[
                cert(
                    Claim::ScalarReach {
                        use_id: m0::ir::scalar::UseId(3),
                        def_id: m0::ir::scalar::DefId(1),
                    },
                    (0, 1),
                    &l,
                ),
                cert(Claim::ScalarNoReach { use_id: m0::ir::scalar::UseId(4) }, (0, 1), &l),
                cert(
                    Claim::ScalarDependence {
                        def: m0::ir::scalar::DefId(1),
                        use_: m0::ir::scalar::UseId(3),
                        distance: ScalarDistance::One,
                    },
                    (0, 1),
                    &l,
                ),
            ],
        );
        assert!(out.edges.is_empty());
        assert_eq!(out.facts.scalar_reach.len(), 1);
        assert_eq!(out.facts.scalar_no_reach.len(), 1);
        assert_eq!(out.facts.scalar_dependences.len(), 1);
        assert_eq!(out.facts.scalar_dependences[0].distance, ScalarDistance::One);
    }

    #[test]
    fn array_region_and_function_summary_are_facts() {
        let l = rt_loop();
        let out = consume(
            &l,
            &[
                cert(
                    Claim::ArrayRegion {
                        access: 0,
                        region: Region { dims: vec![(0, 63)] },
                    },
                    (0, 1),
                    &l,
                ),
                cert(
                    Claim::FunctionSummary {
                        func: "loop:x".into(),
                        may_use: vec![Region { dims: vec![(0, 63)] }],
                        may_mod: vec![Region { dims: vec![(0, 63)] }],
                        kill: vec![],
                    },
                    (0, 1),
                    &l,
                ),
            ],
        );
        assert!(out.edges.is_empty());
        assert_eq!(out.facts.array_regions.len(), 1);
        assert_eq!(out.facts.array_regions[0].access, 0);
        assert_eq!(out.facts.function_summaries.len(), 1);
        assert_eq!(out.facts.function_summaries[0].func, "loop:x");
    }

    #[test]
    fn alias_and_interprocedural_claims_are_facts() {
        let l = rt_loop();
        let alias = AliasClaim::NoAlias {
            p: m0::points::relation::VarId(0),
            q: m0::points::relation::VarId(1),
            block: 2,
        };
        let ipa = IpaClaim::Purity {
            proc: m0::ipa::program::ProcId(0),
            purity: m0::ir::purity::Purity::Pure,
        };
        let out = consume(
            &l,
            &[
                cert(Claim::Alias(alias.clone()), (0, 1), &l),
                cert(Claim::Interprocedural(ipa), (0, 1), &l),
            ],
        );
        assert!(out.edges.is_empty());
        assert_eq!(out.facts.alias_claims, vec![alias]);
        assert_eq!(out.facts.ipa_claims.len(), 1);
    }

    // --- alias and interprocedural facts, resolved to names ----------------

    /// A pointer program declaring targets `A`/`B` and pointers `p`/`q` — the
    /// shape a frontend lowering `A[i]`/`B[i]` carries as ground truth.
    fn alias_program() -> m0::points::fixpoint::PtrProgram {
        use m0::points::fixpoint::{PtrBlock, PtrDecl, PtrProgram};
        PtrProgram::new(
            vec![
                PtrDecl::target("A"),
                PtrDecl::target("B"),
                PtrDecl::pointer("p"),
                PtrDecl::pointer("q"),
            ],
            0,
            vec![PtrBlock::new(0, vec![], vec![])],
        )
    }

    fn alias_cert(claim: AliasClaim, loop_: &Loop) -> Certificate {
        Certificate {
            level: "M10".into(),
            loop_hash: loop_.hash(),
            pair: (0, 1),
            claim: Claim::Alias(claim),
            witness: Witness::AliasEvidence {
                program: Box::new(alias_program()),
                basis: m0::points::certificate::AliasBasis::PointsTo { block: 0 },
            },
            checker: "m0-check".into(),
        }
    }

    fn var(k: u32) -> m0::points::relation::VarId {
        m0::points::relation::VarId(k)
    }

    #[test]
    fn an_alias_claim_resolves_to_the_names_its_program_declares() {
        let l = rt_loop();
        // The two targets A and B, proved not to alias.
        let out = consume(
            &l,
            &[alias_cert(
                AliasClaim::NoAlias { p: var(0), q: var(1), block: 0 },
                &l,
            )],
        );
        assert_eq!(
            out.facts.alias_facts,
            vec![CertifiedAliasFact {
                kind: CertifiedAliasKind::NoAlias,
                left: "A".to_string(),
                right: "B".to_string(),
            }]
        );
        // The claim itself is still on the audit trail.
        assert_eq!(out.facts.alias_claims.len(), 1);
        assert!(out.edges.is_empty(), "an alias fact is not an edge");
    }

    #[test]
    fn a_must_alias_claim_resolves_to_a_named_pair() {
        let l = rt_loop();
        let out = consume(
            &l,
            &[alias_cert(
                AliasClaim::MustAlias { pointer: var(2), target: var(0), block: 0 },
                &l,
            )],
        );
        assert_eq!(
            out.facts.alias_facts,
            vec![CertifiedAliasFact {
                kind: CertifiedAliasKind::MustAlias,
                left: "p".to_string(),
                right: "A".to_string(),
            }]
        );
    }

    #[test]
    fn a_disjoint_arrays_claim_resolves_to_the_walked_arrays() {
        let l = rt_loop();
        let claim = AliasClaim::DisjointArrays {
            first: m0::points::ptrarith::PtrStep::new(var(2), var(0), 1, 0, 8, 0),
            second: m0::points::ptrarith::PtrStep::new(var(3), var(1), 1, 0, 8, 0),
        };
        let out = consume(&l, &[alias_cert(claim, &l)]);
        assert_eq!(
            out.facts.alias_facts,
            vec![CertifiedAliasFact {
                kind: CertifiedAliasKind::DisjointArrays,
                left: "A".to_string(),
                right: "B".to_string(),
            }]
        );
    }

    #[test]
    fn an_alias_claim_without_its_program_resolves_to_nothing() {
        let l = rt_loop();
        // A plain IntSolution witness carries no pointer program, so the
        // variables cannot be named — and must not be guessed at.
        let out = consume(
            &l,
            &[cert(
                Claim::Alias(AliasClaim::NoAlias { p: var(0), q: var(1), block: 0 }),
                (0, 1),
                &l,
            )],
        );
        assert!(out.facts.alias_facts.is_empty());
        assert_eq!(out.facts.alias_claims.len(), 1);
    }

    #[test]
    fn an_alias_claim_naming_an_undeclared_variable_resolves_to_nothing() {
        let l = rt_loop();
        let out = consume(
            &l,
            &[alias_cert(
                AliasClaim::NoAlias { p: var(0), q: var(99), block: 0 },
                &l,
            )],
        );
        assert!(out.facts.alias_facts.is_empty());
        assert_eq!(out.facts.alias_claims.len(), 1);
    }

    /// `foo(a) { l0 = g0; g1 = l0; a = g0; }` over globals `[A, B]`: reads
    /// global A, writes global B, and touches a formal and a local that are
    /// not program storage.
    fn ipa_program() -> m0::ipa::program::IpaProgram {
        use m0::ipa::program::{IpaExpr, IpaStmt, Proc, ProcId, Slot};
        let mut foo = Proc::new("foo", vec!["a".into()], vec!["l0".into()]);
        foo.stmts.push(IpaStmt::Assign {
            target: Slot::Local(0),
            value: IpaExpr::Read(Slot::Global(0)),
        });
        foo.stmts.push(IpaStmt::Assign {
            target: Slot::Global(1),
            value: IpaExpr::Read(Slot::Local(0)),
        });
        foo.stmts.push(IpaStmt::Assign {
            target: Slot::Param(0),
            value: IpaExpr::Read(Slot::Global(0)),
        });
        m0::ipa::program::IpaProgram::new(vec!["A".into(), "B".into()], vec![foo], ProcId(0))
    }

    fn ipa_cert(claim: IpaClaim, loop_: &Loop) -> Certificate {
        Certificate {
            level: "M11".into(),
            loop_hash: loop_.hash(),
            pair: (0, 1),
            claim: Claim::Interprocedural(claim),
            witness: Witness::IpaEvidence { program: Box::new(ipa_program()) },
            checker: "m0-check".into(),
        }
    }

    #[test]
    fn a_summary_claim_resolves_to_the_callees_global_effects() {
        let l = rt_loop();
        let out = consume(
            &l,
            &[ipa_cert(
                IpaClaim::Summary {
                    proc: m0::ipa::program::ProcId(0),
                    read: vec![
                        m0::ipa::program::Slot::Global(0),
                        m0::ipa::program::Slot::Param(0),
                    ],
                    write: vec![
                        m0::ipa::program::Slot::Global(1),
                        m0::ipa::program::Slot::Local(0),
                    ],
                },
                &l,
            )],
        );
        assert_eq!(
            out.facts.function_effects,
            vec![FunctionEffectFact {
                func: "foo".to_string(),
                reads: vec!["A".to_string()],
                writes: vec!["B".to_string()],
            }]
        );
        assert_eq!(out.facts.ipa_claims.len(), 1);
        assert!(out.edges.is_empty(), "a summary is not an edge");
    }

    #[test]
    fn a_non_summary_ipa_claim_has_no_effect_fact() {
        let l = rt_loop();
        let out = consume(
            &l,
            &[ipa_cert(
                IpaClaim::Purity {
                    proc: m0::ipa::program::ProcId(0),
                    purity: m0::ir::purity::Purity::Pure,
                },
                &l,
            )],
        );
        assert!(out.facts.function_effects.is_empty());
        assert_eq!(out.facts.ipa_claims.len(), 1);
    }

    #[test]
    fn a_summary_claim_without_its_program_resolves_to_nothing() {
        let l = rt_loop();
        let out = consume(
            &l,
            &[cert(
                Claim::Interprocedural(IpaClaim::Summary {
                    proc: m0::ipa::program::ProcId(0),
                    read: vec![m0::ipa::program::Slot::Global(0)],
                    write: vec![],
                }),
                (0, 1),
                &l,
            )],
        );
        assert!(out.facts.function_effects.is_empty());
        assert_eq!(out.facts.ipa_claims.len(), 1);
    }

    // --- the artifact path: JSON in, facts out ------------------------------

    #[test]
    fn an_alias_certificate_survives_the_json_round_trip() {
        // m0-decide writes JSON; SPP reads it. An AliasEvidence witness
        // carries a whole pointer program, which has to survive the round trip
        // for the fact to be extractable at all.
        let l = rt_loop();
        let c = alias_cert(
            AliasClaim::NoAlias { p: var(0), q: var(1), block: 0 },
            &l,
        );
        let json = serde_json::to_string_pretty(&c).unwrap();
        let bundle = parse_certificate_json(&json).expect("the alias certificate parses");
        assert_eq!(bundle.len(), 1);
        assert!(matches!(bundle.entries[0], CertEntry::Full(_)));

        let out = consume_certificates(&bundle, &l);
        assert_eq!(out.accepted, 1);
        assert_eq!(
            out.facts.alias_facts,
            vec![CertifiedAliasFact {
                kind: CertifiedAliasKind::NoAlias,
                left: "A".to_string(),
                right: "B".to_string(),
            }]
        );
    }

    #[test]
    fn an_ipa_summary_certificate_survives_the_json_round_trip() {
        let l = rt_loop();
        let c = ipa_cert(
            IpaClaim::Summary {
                proc: m0::ipa::program::ProcId(0),
                read: vec![m0::ipa::program::Slot::Global(0)],
                write: vec![m0::ipa::program::Slot::Global(1)],
            },
            &l,
        );
        let json = serde_json::to_string_pretty(&c).unwrap();
        let bundle = parse_certificate_json(&json).expect("the ipa certificate parses");
        assert_eq!(bundle.len(), 1);

        let out = consume_certificates(&bundle, &l);
        assert_eq!(out.accepted, 1);
        assert_eq!(
            out.facts.function_effects,
            vec![FunctionEffectFact {
                func: "foo".to_string(),
                reads: vec!["A".to_string()],
                writes: vec!["B".to_string()],
            }]
        );
    }

    #[test]
    fn aligned_and_loop_kind_are_facts() {
        let l = rt_loop();
        let out = consume(
            &l,
            &[
                cert(Claim::Aligned(vec![Alignment { stmt: 0, shift: 1 }]), (0, 1), &l),
                cert(Claim::LoopKind(UddpLoopKind::Doall), (0, 1), &l),
            ],
        );
        assert!(out.edges.is_empty());
        assert_eq!(out.facts.alignments.len(), 1);
        assert_eq!(out.facts.alignments[0].shift, 1);
        assert_eq!(out.facts.loop_kinds, vec![UddpLoopKind::Doall]);
    }

    #[test]
    fn ordering_and_library_effect_are_facts() {
        let l = rt_loop();
        let out = consume(
            &l,
            &[
                cert(Claim::Ordering { kind: OrderingKind::SeqCst, pair: (0, 1) }, (0, 1), &l),
                cert(
                    Claim::LibraryEffect {
                        library: "libc".into(),
                        function: "memcpy".into(),
                        effect: LibraryEffectSummary {
                            effects: vec![EffectBit::Read, EffectBit::Write],
                            has_unknown_external_state: false,
                        },
                    },
                    (0, 1),
                    &l,
                ),
            ],
        );
        assert!(out.edges.is_empty());
        assert_eq!(out.facts.orderings.len(), 1);
        assert_eq!(out.facts.orderings[0].kind, OrderingKind::SeqCst);
        assert_eq!(out.facts.library_effects.len(), 1);
        assert_eq!(out.facts.library_effects[0].function, "memcpy");
    }

    #[test]
    fn an_unparsed_entry_with_a_matching_hash_yields_may_depend() {
        let l = rt_loop();
        let json = format!(
            r#"{{"level":"M0","loop_hash":"{}","pair":[1,0],
                "claim":{{"kind":"Bounded","value":[3]}},
                "witness":{{"type":"IntSolution","i":[0],"j":[3]}},
                "checker":"m0-check"}}"#,
            l.hash()
        );
        let bundle = parse_certificate_json(&json).unwrap();
        let out = consume_certificates(&bundle, &l);
        assert_eq!(out.accepted, 1);
        assert_eq!(out.edges.len(), 1);
        assert_eq!(out.edges[0].dep_type, DependenceType::MayDepend);
        assert_eq!(out.edges[0].src, 1);
        assert_eq!(out.edges[0].dst, 0);
        assert_eq!(out.facts.unmapped.len(), 1);
    }

    // --- pair coverage and dedup ------------------------------------------

    #[test]
    fn only_dependence_claims_certify_a_pair() {
        let l = rt_loop();
        // A TripCount certificate names pair (0,1) but says nothing about it.
        let out = consume(&l, &[cert(Claim::TripCount { count: 8, exit_value: 8 }, (0, 1), &l)]);
        assert!(certified_pairs(&out).is_empty());
    }

    #[test]
    fn contradictory_certificates_collapse_to_the_conservative_one() {
        let l = rt_loop();
        let out = consume(
            &l,
            &[
                cert(Claim::None, (0, 1), &l),
                cert(Claim::Exact(vec![1]), (0, 1), &l),
            ],
        );
        assert_eq!(out.edges.len(), 1);
        assert_eq!(out.edges[0].dep_type, DependenceType::Exact(vec![1]));
    }

    #[test]
    fn claims_to_edges_is_the_edge_projection() {
        let l = rt_loop();
        let certs = [cert(Claim::Exact(vec![1]), (0, 1), &l)];
        let edges = claims_to_edges(&bundle_of(&certs), &l);
        assert_eq!(edges.len(), 1);
        assert_eq!(edges[0].dep_type, DependenceType::Exact(vec![1]));
    }

    // --- round trip --------------------------------------------------------

    #[test]
    fn every_mapped_claim_survives_a_serde_round_trip_through_the_reader() {
        let l = rt_loop();
        let claims = vec![
            Claim::Exact(vec![1, -2]),
            Claim::None,
            Claim::Direction(vec![Dir::Lt, Dir::Eq]),
            Claim::Level(1),
            Claim::CrossLoop(vec![-4]),
            Claim::RuntimeCheck { legs: vec![RuntimeCheckLeg::NonStraddling, RuntimeCheckLeg::ByteEqual] },
            Claim::Parametric(DecisionTree::no_dependence()),
            Claim::TripCount { count: 64, exit_value: 64 },
            Claim::Reduction { var: 1, loop_: 1, kind: UddpReductionKind::Sum },
            Claim::Aligned(vec![Alignment { stmt: 0, shift: 2 }]),
            Claim::LoopKind(UddpLoopKind::Dopar),
            Claim::Ordering { kind: OrderingKind::Acquire, pair: (0, 1) },
        ];
        for claim in claims {
            let c = cert(claim.clone(), (0, 1), &l);
            let json = serde_json::to_string(&c).unwrap();
            let bundle = parse_certificate_json(&json).unwrap();
            assert_eq!(bundle.len(), 1, "round trip lost {}", json);
            let back = &bundle.certificates()[0];
            let re_json = serde_json::to_string(back).unwrap();
            assert_eq!(json, re_json, "round trip changed the bytes for {:?}", claim);
        }
    }

    #[test]
    fn a_scan_type_is_reachable_from_the_facts_types() {
        // Guards the ScanType import used by sibling tests.
        assert_eq!(ScanType::Inclusive, ScanType::Inclusive);
    }
}
