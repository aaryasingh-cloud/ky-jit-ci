//! SPP Layer 1 — Dependence Engine
//!
//! Complete dependence analysis pipeline integrating:
//! - UDDP M0-M13 (static dependence proof) — consumed **as certificates**
//!   (`m0-decide` → `cert.json` → [`crate::layer1::cert`]), never by calling
//!   into `m0::decide` (AGENTS.md §5 artifact-only boundary)
//! - Interprocedural alias analysis (context-sensitive, field-sensitive, summary-cached)
//! - Dependence polyhedra (multi-dimensional)
//! - Non-affine dependence (gray zone: range-based runtime disambiguation)
//! - Reduction generalization (arbitrary AC ops via idempotence proof)
//! - Recurrence decomposition (prefix scans, parallel scans)
//! - Cross-iteration alias speculation (profile-guided, cached)
//! - Memory-model awareness (atomics, fences, acquire/release)
//! - Effect summaries (READ/WRITE/ALLOCATE/THROW/BLOCK/ATOMIC/IO/UNKNOWN)
//! - Library-effect summaries
//!
//! # Input
//!
//! The pipeline runs on a real [`m0::ir::Loop`]. [`crate::common::LoopStub`]
//! survives only as a compatibility shim
//! ([`spp_layer1_analyze_stub`]) for callers that have nothing but a depth.
//!
//! # What happens without a certificate
//!
//! A certificate is the only thing that can *prove* a dependence (or its
//! absence). With no certificate for an access pair, SPP applies a conservative
//! pre-pass: two accesses on **different base names** are different arrays and
//! cannot depend; two **reads** never conflict; anything else is
//! [`DependenceType::MayDepend`]. So an uncertified loop is never silently
//! `Doall` — it is `Unknown` unless something proves otherwise.

pub mod alias;
pub mod cert;
pub mod effects;
pub mod memory_model;
pub mod non_affine;
pub mod polyhedra;
pub mod reductions;
pub mod recurrences;
pub mod types;

// Re-export all types from layer1::types
pub use crate::layer1::types::{
    DependenceAnalysis, Layer1Config, LoopKind, EnumCaps, EffectSummary,
    DependenceType, Direction, ReductionKind, ScanType, NonAffineDependence,
    ParallelizationResult, MemoryOrder, AtomicOp, AliasInfo, ReductionInfo,
    RecurrenceInfo, CrossLoopDependence, DependenceEdge, RuntimeTest, OrderedDependence,
};

// Re-export the certificate-consumption surface (AGENTS.md §8 item 1).
pub use crate::layer1::cert::{
    claims_to_edges, consume_certificates, dedup_edges, parse_certificate_json,
    read_certificate_file, verify_loop_hash, CertBundle, CertConsumption, CertEntry, CertFacts,
};

use m0::certificate::Certificate;
use m0::ir::{AccessKind, IndexKind, Loop};

use crate::common::ipa::IpaProgram;
use crate::common::LoopStub;
use crate::layer1::alias::{build_alias_info_standalone, build_alias_info_with_program, merge_certified_alias_facts};
use crate::layer1::effects::loop_effect_summary_with_calls;
use crate::layer1::memory_model::analyze_memory_model;
use crate::layer1::non_affine::{
    analyze_non_affine_facts, analyze_non_affine_pair_facts, non_affine_dependence_of,
    NonAffineFact, NonAffinePairFact,
};
use crate::layer1::polyhedra::{build_dependence_polyhedra, polyhedra_to_edges};
use crate::layer1::reductions::detect_reductions;
use crate::layer1::recurrences::detect_recurrences;

/// A dependence analysis together with the certificate audit trail that
/// produced it: the facts with no edge representation, and every certificate
/// that was rejected or degraded. The plain [`DependenceAnalysis`] is what
/// Layers 2-5 consume; this is what a human (or a certification gate) reads.
#[derive(Debug, Clone)]
pub struct CertifiedAnalysis {
    pub analysis: DependenceAnalysis,
    pub facts: CertFacts,
    /// Structured non-affine classifications: one fact per non-affine access
    /// (its pattern and provable bounds) and one per same-base pair. The
    /// [`DependenceAnalysis`] carries the dependences derived from these;
    /// these are the machine-readable form behind them.
    pub non_affine_facts: Vec<NonAffineFact>,
    pub non_affine_pair_facts: Vec<NonAffinePairFact>,
    /// One string per rejected or degraded certificate.
    pub errors: Vec<String>,
    pub accepted_certs: usize,
    pub rejected_certs: usize,
}

/// Main entry point for Layer 1 dependence analysis.
///
/// Runs SPP's own analyzers over the loop and the conservative pre-pass; no
/// UDDP certificate is consulted, so nothing is *proved* — see the module docs.
pub fn spp_layer1_analyze(loop_: &Loop, config: &Layer1Config) -> DependenceAnalysis {
    spp_layer1_analyze_with_certs(loop_, &[], config)
}

/// Analyze `loop_` with UDDP certificates in hand (the `m0-decide` → SPP path).
///
/// Every certificate is hash-verified against `loop_` first; a certificate for
/// a different loop contributes nothing and is reported in
/// [`CertifiedAnalysis::errors`].
pub fn spp_layer1_analyze_with_certs(
    loop_: &Loop,
    certs: &[Certificate],
    config: &Layer1Config,
) -> DependenceAnalysis {
    spp_layer1_analyze_full(loop_, None, certs, config).analysis
}

/// Analyze `loop_` with an interprocedural program context, so the real
/// [`crate::layer1::alias::InterproceduralAliasAnalyzer`] runs instead of the
/// standalone base-name alias pass.
pub fn spp_layer1_analyze_with_program(
    loop_: &Loop,
    program: Option<&IpaProgram>,
    config: &Layer1Config,
) -> DependenceAnalysis {
    spp_layer1_analyze_full(loop_, program, &[], config).analysis
}

/// The full pipeline: certificates + optional program context, returning the
/// analysis and its audit trail.
pub fn spp_layer1_analyze_full(
    loop_: &Loop,
    program: Option<&IpaProgram>,
    certs: &[Certificate],
    config: &Layer1Config,
) -> CertifiedAnalysis {
    analyze_with_bundle(loop_, program, &CertBundle::from_certificates(certs), config)
}

/// The pipeline over an already-parsed certificate bundle, so entries SPP
/// could not fully understand (an unknown claim variant, an unknown witness
/// shape) survive into the analysis instead of being dropped on the floor.
fn analyze_with_bundle(
    loop_: &Loop,
    program: Option<&IpaProgram>,
    bundle: &CertBundle,
    config: &Layer1Config,
) -> CertifiedAnalysis {
    // The loop's identity is m0's own hash of the loop, reused byte-for-byte.
    let loop_hash = loop_.hash();

    // 1. UDDP certificates: verify, then map claims → edges / reductions /
    //    cross-loop dependences / facts.
    let mut consumed = crate::layer1::cert::consume_certificates(bundle, loop_);
    let certified = crate::layer1::cert::certified_pairs(&consumed);
    let mut edges = std::mem::take(&mut consumed.edges);

    // 2. Interprocedural alias analysis, then the certificate-proven alias
    //    facts on top of it: a certified pair refines what base names alone
    //    can say (AGENTS.md §5.1, `Claim::Alias`).
    let mut alias_info = if config.enable_ipa {
        match program {
            Some(prog) => build_alias_info_with_program(loop_, prog, config.max_contexts),
            None => build_alias_info_standalone(loop_),
        }
    } else {
        AliasInfo {
            may_alias: vec![],
            must_alias: vec![],
            no_alias: vec![],
            disjoint_arrays: vec![],
        }
    };
    merge_certified_alias_facts(&mut alias_info, &consumed.facts.alias_facts, loop_);

    // 3. Non-affine dependence (gray zone): the dependences, plus the
    //    structured facts they are derived from.
    let non_affine_pair_facts = if config.enable_non_affine {
        analyze_non_affine_pair_facts(loop_)
    } else {
        vec![]
    };
    let non_affine_deps: Vec<NonAffineDependence> = non_affine_pair_facts
        .iter()
        .map(non_affine_dependence_of)
        .collect();
    let non_affine_facts = if config.enable_non_affine {
        analyze_non_affine_facts(loop_)
    } else {
        vec![]
    };

    // 4. Conservative pre-pass: every access pair no certificate certifies.
    //    The certified alias facts are consulted so a pair a certificate
    //    relates (must-alias or may-alias) is not silently dropped as
    //    "different arrays".
    for edge in conservative_edges(loop_, &non_affine_deps, &consumed.facts.alias_facts) {
        if !certified.contains(&(edge.src, edge.dst)) {
            edges.push(edge);
        }
    }
    edges = dedup_edges(edges);

    // 5. Dependence polyhedra, built from the same certificates. They
    //    supplement the claim mapping for pairs it did not produce an edge for
    //    (the claim mapper stays the authority, so a pair is never counted
    //    twice).
    let polyhedra = build_dependence_polyhedra(
        loop_,
        &bundle.certificates().into_iter().cloned().collect::<Vec<_>>(),
    );
    for edge in polyhedra_to_edges(&polyhedra, loop_) {
        if !edges.iter().any(|e| e.src == edge.src && e.dst == edge.dst) {
            edges.push(edge);
        }
    }

    // 5.5 Region-driven legality: certified per-access regions, licensed by
    //    a consistent FunctionSummary, refute the pre-pass's same-base
    //    MayDepend guesses when the two accesses touch disjoint element
    //    boxes. Only uncertified pairs are refined — a pair a certificate
    //    actually certified (even to MayDepend, via an unmapped claim) is
    //    the certificate's word against SPP's own reasoning, and the
    //    certificate wins.
    if let Some(regions) =
        crate::layer1::cert::certified_access_regions(&consumed.facts, loop_)
    {
        edges.retain(|e| {
            !matches!(e.dep_type, DependenceType::MayDepend)
                || certified.contains(&(e.src, e.dst))
                || !regions_disjoint(&regions, e.src, e.dst)
        });
    }

    // 6. Reduction detection. SPP's own statement-level detection is gated by
    //    the config; a *certified* reduction is an artifact fact and is always
    //    recorded — dropping a proved fact can only lose parallelism.
    let mut reduction_infos: Vec<ReductionInfo> = if config.enable_reductions {
        detect_reductions(loop_)
            .into_iter()
            .map(|r| ReductionInfo {
                var: r.var,
                kind: r.kind,
                loop_level: r.loop_level,
                access_indices: r.access_indices,
            })
            .collect()
    } else {
        vec![]
    };
    for certified_reduction in std::mem::take(&mut consumed.reductions) {
        if !reduction_infos
            .iter()
            .any(|r| r.var == certified_reduction.var && r.kind == certified_reduction.kind)
        {
            reduction_infos.push(certified_reduction);
        }
    }

    // 7. Recurrence detection.
    let recurrence_infos: Vec<RecurrenceInfo> = detect_recurrences(loop_)
        .into_iter()
        .map(|r| RecurrenceInfo {
            var: r.var,
            scan_type: r.scan_type,
            loop_level: r.loop_level,
            access_indices: r.access_indices,
        })
        .collect();

    // 8. Effect summaries, then the memory model over them. A call in the
    //    body takes its effects from a certified summary or from the program's
    //    call graph when either is available, rather than per-op alone.
    let effect_summary = EffectSummary::from(&loop_effect_summary_with_calls(
        loop_,
        &consumed.facts.function_effects,
        program,
    ));
    let (ordered_deps, mem_result) = if config.enable_memory_model {
        analyze_memory_model(loop_, &effect_summary)
    } else {
        // Not analyzed is not "parallelizable": it is unknown.
        (vec![], ParallelizationResult::Unknown)
    };
    let _ = ordered_deps; // the IR carries no ordering facts; see memory_model.rs

    // Classify the loop kind from the real edge set.
    let loop_kind = classify_loop_kind(&edges, &non_affine_deps, mem_result);

    CertifiedAnalysis {
        analysis: DependenceAnalysis {
            loop_hash,
            edges,
            loop_kind,
            reductions: reduction_infos,
            recurrences: recurrence_infos,
            alias_info,
            effect_summary,
            cross_loop_deps: std::mem::take(&mut consumed.cross_loop),
            non_affine_deps,
        },
        facts: consumed.facts,
        non_affine_facts,
        non_affine_pair_facts,
        errors: consumed.errors,
        accepted_certs: consumed.accepted,
        rejected_certs: consumed.rejected,
    }
}

/// Read `cert.json` (the file `m0-decide` writes), verify it against `loop_`,
/// and run the pipeline. This is the end-to-end artifact path.
pub fn spp_layer1_analyze_cert_file(
    loop_: &Loop,
    cert_path: impl AsRef<std::path::Path>,
    config: &Layer1Config,
) -> crate::common::Result<DependenceAnalysis> {
    let bundle = read_certificate_file(cert_path)?;
    Ok(analyze_with_bundle(loop_, None, &bundle, config).analysis)
}

/// Compatibility shim for callers that still hold a [`LoopStub`]: builds the
/// degenerate loop the stub describes (depth IVs, empty body) and keeps the
/// stub's placeholder hash as the analysis identity.
pub fn spp_layer1_analyze_stub(loop_stub: &LoopStub, config: &Layer1Config) -> DependenceAnalysis {
    let mut analysis = spp_layer1_analyze(&loop_stub.to_loop(), config);
    analysis.loop_hash = loop_stub.hash.clone();
    analysis
}

/// Is this access's index a plain affine `index · iv + offset`? A guard only
/// narrows the IV domain, so a guarded affine access is still plain; an
/// indirection, a range expression, a surface expression or a non-affine
/// `IndexKind` is not.
fn is_plain_affine(access: &m0::ir::Access) -> bool {
    matches!(access.index_kind, IndexKind::Affine)
        && access.indirect.is_none()
        && access.range.is_none()
        && access.expr.is_none()
}

/// The conservative pre-pass: for every ordered access pair, what can be said
/// with no certificate at all?
///
/// - different base names → different arrays (UDDP base-name semantics), no
///   dependence, no edge — unless a **certified** alias fact relates the two
///   bases, in which case the pair is reported;
/// - two reads → never conflict, no edge;
/// - a non-affine pair already reported by
///   [`crate::layer1::non_affine::analyze_non_affine_dependences`]
///   → left to that analyzer;
/// - anything else (same base, at least one write) → [`DependenceType::MayDepend`].
///
/// This never *proves* independence beyond the alias facts above, so an
/// uncertified loop can never be classified `Doall` by accident.
fn conservative_edges(
    loop_: &Loop,
    non_affine_deps: &[NonAffineDependence],
    alias_facts: &[crate::layer1::cert::CertifiedAliasFact],
) -> Vec<DependenceEdge> {
    let n = loop_.body.len();
    let mut out = Vec::new();
    for p in 0..n {
        for q in 0..n {
            if p == q {
                continue;
            }
            let ap = &loop_.body[p];
            let aq = &loop_.body[q];
            let plain = is_plain_affine(ap) && is_plain_affine(aq);
            if !plain && non_affine_deps.iter().any(|d| d.src == p && d.dst == q) {
                continue;
            }
            if ap.base != aq.base && !certified_alias_relates(alias_facts, &ap.base, &aq.base) {
                continue;
            }
            if matches!(ap.kind, AccessKind::Read) && matches!(aq.kind, AccessKind::Read) {
                continue;
            }
            out.push(DependenceEdge {
                src: p,
                dst: q,
                dep_type: DependenceType::MayDepend,
                level: 0,
                distance: vec![],
                direction: vec![],
            });
        }
    }
    out
}

/// Does a *certified* alias fact relate two differently named bases — proving
/// they are the same storage (`MustAlias`) or that they may be (`MayAlias`)?
///
/// Either refutes the base-name reading of the two names as different arrays,
/// so the pre-pass must report the pair rather than treat the names as
/// unrelated: a certified `MayAlias` is exactly the case where dropping the
/// pair could let a loop whose two accesses may touch the same storage be
/// classified `Doall`. A certified `NoAlias`/`DisjointArrays` confirms the
/// base-name fact and relates nothing.
///
/// The facts are consulted directly rather than through the merged
/// [`AliasInfo`]: the interprocedural pass records `may_alias` pairs between a
/// loop base and a *parameter* name, which is not a loop base and says nothing
/// about two of the loop's own bases.
fn certified_alias_relates(
    facts: &[crate::layer1::cert::CertifiedAliasFact],
    a: &str,
    b: &str,
) -> bool {
    use crate::layer1::cert::CertifiedAliasKind as Kind;
    facts.iter().any(|f| {
        matches!(f.kind, Kind::MustAlias | Kind::MayAlias)
            && ((f.left == a && f.right == b) || (f.left == b && f.right == a))
    })
}

/// Are the certified regions of two accesses disjoint element boxes?
///
/// Conservative on every ambiguity: a missing region, an arity mismatch
/// (`Region::intersect`'s `None`), or a non-empty intersection all count as
/// "not disjoint", so the caller keeps the edge. Only an intersection that
/// exists and is empty refutes — two boxes of the same index space with no
/// element in common cannot carry a data dependence between their accesses.
fn regions_disjoint(
    regions: &crate::layer1::cert::CertifiedAccessRegions,
    src: usize,
    dst: usize,
) -> bool {
    let (Some(rs), Some(rd)) = (regions.per_access.get(src), regions.per_access.get(dst)) else {
        return false;
    };
    match rs.intersect(rd) {
        Some(i) => i.is_empty(),
        None => false,
    }
}

/// Classify the loop kind based on dependence analysis (Wolfe Ch. 9).
///
/// The ladder, most constrained first:
/// 1. a memory-model race or a required fence → `Sequential`; an unanalyzed
///    memory model → `Unknown` (never `Doall` by default);
/// 2. a must-depend → `Sequential`;
/// 3. a carried dependence (level inside the distance vector) → `Forall` when
///    every carried distance is backward (RHS-first is a real strategy),
///    otherwise `Sequential`. SPP's edges do not carry the flow/anti/output
///    *kind*, so a carried dependence can never be certified `Dopar` here —
///    that would be an unsound claim, and it is why a runtime check never
///    rescues one: every checkable edge is *per-pair* (`cert::runtime_check_test`
///    names one pair, and so does the non-affine analyzer), so a check on
///    another pair says nothing about this carried dependence;
/// 4. an undecided dependence (`MayDepend`, `Unknown`, `Parametric`,
///    `Conditional`) → `Unknown`;
/// 5. a runtime-checkable dependence → `Dopar` (the check licenses it);
/// 6. nothing left → `Doall`. `Reduction` and `Recurrence` edges fall
///    through to this rung rather than to rung 4: both are parallelizable
///    (a recognized reduction's partial states are private, and a
///    recurrence is a prefix scan), so they are neither undecided nor
///    carried and never serialize the loop. The pipeline records
///    reductions and recurrences as `ReductionInfo`/`RecurrenceInfo`
///    rather than as edges, so this documents the vocabulary's behavior
///    for a caller that does carry one — pinned by tests.
fn classify_loop_kind(
    edges: &[DependenceEdge],
    non_affine_deps: &[NonAffineDependence],
    mem_result: ParallelizationResult,
) -> LoopKind {
    use crate::layer1::types::{DependenceType, LoopKind};

    // 1. Memory model.
    match mem_result {
        ParallelizationResult::DataRace | ParallelizationResult::RequiresSeqCstFence => {
            return LoopKind::Sequential
        }
        ParallelizationResult::Unknown => return LoopKind::Unknown,
        ParallelizationResult::Parallelizable => {}
    }

    let undecided = |dt: &DependenceType| {
        matches!(
            dt,
            DependenceType::MayDepend
                | DependenceType::Unknown
                | DependenceType::Parametric(_)
                | DependenceType::Conditional(_)
        )
    };

    // 2. Must-depend is serial by definition.
    if edges
        .iter()
        .any(|e| matches!(e.dep_type, DependenceType::MustDepend))
    {
        return LoopKind::Sequential;
    }

    let has_undecided = edges.iter().any(|e| undecided(&e.dep_type))
        || non_affine_deps.iter().any(|d| undecided(&d.dep_type));

    let has_runtime_checkable = edges
        .iter()
        .any(|e| matches!(e.dep_type, DependenceType::RuntimeCheckable { .. }))
        || non_affine_deps
            .iter()
            .any(|d| matches!(d.dep_type, DependenceType::RuntimeCheckable { .. }));

    // A dependence is carried when its level sits inside the distance vector.
    let carried: Vec<&DependenceEdge> = edges
        .iter()
        .filter(|e| {
            matches!(e.dep_type, DependenceType::Exact(_) | DependenceType::Bounded(_))
                && e.level < e.distance.len()
        })
        .collect();

    // 3. Carried. A proved carried dependence outranks a runtime check: the
    //    checkable edges are per-pair, so an unrelated one never rescues this
    //    dependence (and `Dopar` for a carried dependence is the unsound
    //    claim the ladder above rules out).
    if !carried.is_empty() {
        let all_backward = carried.iter().all(|e| {
            !e.direction.is_empty()
                && e.direction
                    .iter()
                    .all(|d| matches!(d, Direction::Lt | Direction::Eq))
        });
        let all_forward = carried.iter().all(|e| {
            !e.direction.is_empty()
                && e.direction
                    .iter()
                    .all(|d| matches!(d, Direction::Gt | Direction::Eq))
        });
        if all_backward && !all_forward {
            LoopKind::Forall
        } else {
            LoopKind::Sequential
        }
    } else if has_undecided {
        // 4.
        LoopKind::Unknown
    } else if has_runtime_checkable {
        // 5.
        LoopKind::Dopar
    } else {
        // 6.
        LoopKind::Doall
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use m0::ir::{Access, AccessKind, IV, OffsetValue};

    /// `for (i = 0; i < 64; i++) { A[i] = A[i-1] + 1; }` — a carried
    /// dependence (write A[i] reads what iteration i-1 wrote).
    fn carried_loop() -> Loop {
        Loop {
            depth: 1,
            ivs: vec![IV::new("i", 0, 64, 1)],
            body: vec![
                Access {
    array_length: None,
                    kind: AccessKind::Write,
                    base: "A".into(),
                    index: vec![1],
                    elem_size: 8,
                    offset: OffsetValue::Const(0),
                    expr: None,
                    indirect: None,
                    guard: None,
                    range: None,
                    index_kind: IndexKind::Affine,
                },
                Access {
    array_length: None,
                    kind: AccessKind::Read,
                    base: "A".into(),
                    index: vec![1],
                    elem_size: 8,
                    offset: OffsetValue::Const(-1),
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

    /// `for (i = 0; i < 64; i++) { B[i] = A[i]; }` — distinct arrays, so the
    /// base-name alias pass proves independence with no certificate at all.
    fn doall_loop() -> Loop {
        Loop {
            depth: 1,
            ivs: vec![IV::new("i", 0, 64, 1)],
            body: vec![
                Access {
    array_length: None,
                    kind: AccessKind::Write,
                    base: "B".into(),
                    index: vec![1],
                    elem_size: 8,
                    offset: OffsetValue::Const(0),
                    expr: None,
                    indirect: None,
                    guard: None,
                    range: None,
                    index_kind: IndexKind::Affine,
                },
                Access {
    array_length: None,
                    kind: AccessKind::Read,
                    base: "A".into(),
                    index: vec![1],
                    elem_size: 8,
                    offset: OffsetValue::Const(0),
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

    fn cert(claim: m0::certificate::Claim, pair: (usize, usize), loop_: &Loop) -> Certificate {
        Certificate {
            level: "M0".into(),
            loop_hash: loop_.hash(),
            pair,
            claim,
            witness: m0::certificate::Witness::IntSolution { i: vec![0], j: vec![1] },
            checker: "m0-check".into(),
        }
    }

    #[test]
    fn test_doall_classification_without_a_certificate() {
        // Distinct bases: the alias pre-pass proves independence, so Doall is
        // sound even with no certificate in hand.
        let analysis = spp_layer1_analyze(&doall_loop(), &Layer1Config::default());
        assert_eq!(analysis.loop_kind, LoopKind::Doall);
        assert!(analysis.edges.is_empty());
    }

    #[test]
    fn an_uncertified_same_base_loop_is_unknown_not_doall() {
        // No certificate: the carried dependence is not proved, and nothing
        // licenses calling this Doall.
        let analysis = spp_layer1_analyze(&carried_loop(), &Layer1Config::default());
        assert_eq!(analysis.loop_kind, LoopKind::Unknown);
        assert!(!analysis.edges.is_empty());
        assert!(analysis
            .edges
            .iter()
            .all(|e| matches!(e.dep_type, DependenceType::MayDepend)));
    }

    #[test]
    fn a_none_certificate_makes_the_same_base_loop_doall() {
        let l = carried_loop();
        let certs = [
            cert(m0::certificate::Claim::None, (0, 1), &l),
            cert(m0::certificate::Claim::None, (1, 0), &l),
        ];
        let analysis = spp_layer1_analyze_with_certs(&l, &certs, &Layer1Config::default());
        assert_eq!(analysis.loop_kind, LoopKind::Doall);
        assert_eq!(analysis.edges.len(), 2);
        assert!(analysis
            .edges
            .iter()
            .all(|e| matches!(e.dep_type, DependenceType::None)));
    }

    #[test]
    fn an_exact_carried_dependence_is_not_doall() {
        let l = carried_loop();
        // The write A[i] is read by A[i+1]: a forward carried dependence.
        let certs = [cert(m0::certificate::Claim::Exact(vec![1]), (1, 0), &l)];
        let analysis = spp_layer1_analyze_with_certs(&l, &certs, &Layer1Config::default());
        assert_ne!(analysis.loop_kind, LoopKind::Doall);
        assert_eq!(analysis.loop_kind, LoopKind::Sequential);
        let e = analysis
            .edges
            .iter()
            .find(|e| matches!(e.dep_type, DependenceType::Exact(_)))
            .expect("the Exact edge");
        assert_eq!(e.distance, vec![1]);
        assert_eq!(e.direction, vec![Direction::Gt]);
        assert_eq!(e.level, 0);
    }

    #[test]
    fn a_backward_carried_dependence_is_forall() {
        let l = carried_loop();
        let certs = [cert(m0::certificate::Claim::Exact(vec![-1]), (0, 1), &l)];
        let analysis = spp_layer1_analyze_with_certs(&l, &certs, &Layer1Config::default());
        assert_eq!(analysis.loop_kind, LoopKind::Forall);
    }

    #[test]
    fn a_carried_dependence_claim_is_sequential_and_its_control_stays_unknown() {
        // B.2 (the §9.5 amendment recorded in docs/stubs.md): m0's F-1
        // uniqueness gate withdraws `Claim::Exact` from a pair whose true
        // distance SET is non-unique and emits `Claim::CarriedDependence`
        // instead — existence only, witnessed by one colliding pair, with no
        // distance and no carried level. SPP maps it to a must-depend edge
        // (`cert.rs` `map_claim`), so the loop is honestly `Sequential`.
        let l = carried_loop();
        // m0-decide certifies every ordered pair; one direction is enough to
        // exercise the mapping, and the other stays on the pre-pass.
        let certs = [cert(m0::certificate::Claim::CarriedDependence, (0, 1), &l)];
        let analysis = spp_layer1_analyze_with_certs(&l, &certs, &Layer1Config::default());
        assert_eq!(analysis.loop_kind, LoopKind::Sequential);
        assert_ne!(analysis.loop_kind, LoopKind::Doall);
        assert_ne!(analysis.loop_kind, LoopKind::Dopar);
        // The edge the claim produced carries neither a distance nor a
        // direction, so no wavefront step and no interchange legality can be
        // read out of it — the claim certifies existence and nothing else.
        let carried = analysis
            .edges
            .iter()
            .find(|e| matches!(e.dep_type, DependenceType::MustDepend))
            .expect("Claim::CarriedDependence maps to a MustDepend edge");
        assert!(
            carried.distance.is_empty(),
            "no distance may be derived: {:?}",
            carried.distance
        );
        assert!(
            carried.direction.is_empty(),
            "no direction may be derived: {:?}",
            carried.direction
        );
        // Control: the same loop with no certificate keeps its old kind. The
        // claim is what moved it, not the loop.
        let control = spp_layer1_analyze(&l, &Layer1Config::default());
        assert_eq!(control.loop_kind, LoopKind::Unknown);
    }

    #[test]
    fn a_runtime_check_certificate_is_dopar() {
        let l = carried_loop();
        // m0-decide certifies every ordered pair; both directions of the
        // anti-dependence carry the same run-time test.
        let claim = m0::certificate::Claim::RuntimeCheck {
            legs: vec![
                m0::certificate::RuntimeCheckLeg::NonStraddling,
                m0::certificate::RuntimeCheckLeg::ByteEqual,
            ],
        };
        let certs = [cert(claim.clone(), (0, 1), &l), cert(claim, (1, 0), &l)];
        let analysis = spp_layer1_analyze_with_certs(&l, &certs, &Layer1Config::default());
        assert_eq!(analysis.loop_kind, LoopKind::Dopar);
        assert!(analysis
            .edges
            .iter()
            .all(|e| matches!(e.dep_type, DependenceType::RuntimeCheckable { .. })));
    }

    #[test]
    fn a_runtime_check_on_one_direction_leaves_the_other_undecided() {
        // Certifying only (0,1) leaves (1,0) to the conservative pre-pass, and
        // an undecided pair outranks a checkable one.
        let l = carried_loop();
        let certs = [cert(
            m0::certificate::Claim::RuntimeCheck {
                legs: vec![m0::certificate::RuntimeCheckLeg::NonStraddling],
            },
            (0, 1),
            &l,
        )];
        let analysis = spp_layer1_analyze_with_certs(&l, &certs, &Layer1Config::default());
        assert_eq!(analysis.loop_kind, LoopKind::Unknown);
    }

    #[test]
    fn a_may_depend_edge_is_unknown() {
        let l = carried_loop();
        let certs = [cert(m0::certificate::Claim::Direction(vec![m0::certificate::Dir::Gt]), (0, 1), &l)];
        let analysis = spp_layer1_analyze_with_certs(&l, &certs, &Layer1Config::default());
        assert_eq!(analysis.loop_kind, LoopKind::Unknown);
    }

    /// `for (i = 0; i < 1000; i++) { A[i] = A[i + 1000]; }` — same base, but
    /// the write box [0,999] and the read box [1000,1999] are disjoint. The
    /// conservative pre-pass cannot see past the base name, so without a
    /// certificate the loop is Unknown.
    fn disjoint_box_loop() -> Loop {
        Loop {
            depth: 1,
            ivs: vec![IV::new("i", 0, 1000, 1)],
            body: vec![
                Access {
    array_length: None,
                    kind: AccessKind::Write,
                    base: "A".into(),
                    index: vec![1],
                    elem_size: 8,
                    offset: OffsetValue::Const(0),
                    expr: None,
                    indirect: None,
                    guard: None,
                    range: None,
                    index_kind: IndexKind::Affine,
                },
                Access {
    array_length: None,
                    kind: AccessKind::Read,
                    base: "A".into(),
                    index: vec![1],
                    elem_size: 8,
                    offset: OffsetValue::Const(1000),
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

    #[test]
    fn a_function_summary_with_disjoint_regions_refutes_may_depend_edges() {
        // Per-access `Claim::ArrayRegion` facts plus a consistent
        // `Claim::FunctionSummary` (the loop-level certificate that the region
        // derivation is complete) prove the two same-base accesses touch
        // disjoint element boxes, so both pre-pass MayDepend edges are
        // refuted and the loop classifies Doall.
        let l = disjoint_box_loop();
        let write_region = m0::region::Region { dims: vec![(0, 999)] };
        let read_region = m0::region::Region { dims: vec![(1000, 1999)] };
        let certs = [
            cert(
                m0::certificate::Claim::ArrayRegion {
                    access: 0,
                    region: write_region.clone(),
                },
                (0, 1),
                &l,
            ),
            cert(
                m0::certificate::Claim::ArrayRegion {
                    access: 1,
                    region: read_region.clone(),
                },
                (0, 1),
                &l,
            ),
            cert(
                m0::certificate::Claim::FunctionSummary {
                    func: format!("loop:{}", l.hash()),
                    may_use: vec![write_region.clone(), read_region.clone()],
                    may_mod: vec![write_region.clone()],
                    kill: vec![write_region.clone()],
                },
                (0, 1),
                &l,
            ),
        ];
        let analysis = spp_layer1_analyze_with_certs(&l, &certs, &Layer1Config::default());
        assert!(
            analysis.edges.is_empty(),
            "certified disjoint boxes refute both MayDepend edges, got {:?}",
            analysis.edges
        );
        assert_eq!(analysis.loop_kind, LoopKind::Doall);
    }

    #[test]
    fn disjoint_regions_without_a_function_summary_do_not_refute() {
        // The per-access regions alone are not enough: without the
        // loop-level FunctionSummary attesting the region derivation is
        // complete, the pre-pass edges stand.
        let l = disjoint_box_loop();
        let certs = [
            cert(
                m0::certificate::Claim::ArrayRegion {
                    access: 0,
                    region: m0::region::Region { dims: vec![(0, 999)] },
                },
                (0, 1),
                &l,
            ),
            cert(
                m0::certificate::Claim::ArrayRegion {
                    access: 1,
                    region: m0::region::Region { dims: vec![(1000, 1999)] },
                },
                (0, 1),
                &l,
            ),
        ];
        let analysis = spp_layer1_analyze_with_certs(&l, &certs, &Layer1Config::default());
        assert!(!analysis.edges.is_empty());
        assert_eq!(analysis.loop_kind, LoopKind::Unknown);
    }

    #[test]
    fn an_inconsistent_function_summary_does_not_refute() {
        // A tampered summary (may_use missing the read region) fails the
        // consistency check against the per-access facts, so nothing is
        // refined — the tamper cannot widen what the regions license.
        let l = disjoint_box_loop();
        let write_region = m0::region::Region { dims: vec![(0, 999)] };
        let certs = [
            cert(
                m0::certificate::Claim::ArrayRegion {
                    access: 0,
                    region: write_region.clone(),
                },
                (0, 1),
                &l,
            ),
            cert(
                m0::certificate::Claim::ArrayRegion {
                    access: 1,
                    region: m0::region::Region { dims: vec![(1000, 1999)] },
                },
                (0, 1),
                &l,
            ),
            cert(
                m0::certificate::Claim::FunctionSummary {
                    func: format!("loop:{}", l.hash()),
                    may_use: vec![write_region.clone()],
                    may_mod: vec![write_region.clone()],
                    kill: vec![write_region.clone()],
                },
                (0, 1),
                &l,
            ),
        ];
        let analysis = spp_layer1_analyze_with_certs(&l, &certs, &Layer1Config::default());
        assert!(!analysis.edges.is_empty());
        assert_eq!(analysis.loop_kind, LoopKind::Unknown);
    }

    #[test]
    fn overlapping_regions_are_not_refuted() {
        // Same shape as the refuting test but the boxes overlap: the carried
        // loop's own regions ([0,63] write, [0,62] read) intersect, so the
        // edges stand even with a consistent summary.
        let l = carried_loop();
        let write_region = m0::region::Region { dims: vec![(0, 63)] };
        let read_region = m0::region::Region { dims: vec![(0, 62)] };
        let certs = [
            cert(
                m0::certificate::Claim::ArrayRegion {
                    access: 0,
                    region: write_region.clone(),
                },
                (0, 1),
                &l,
            ),
            cert(
                m0::certificate::Claim::ArrayRegion {
                    access: 1,
                    region: read_region.clone(),
                },
                (0, 1),
                &l,
            ),
            cert(
                m0::certificate::Claim::FunctionSummary {
                    func: format!("loop:{}", l.hash()),
                    may_use: vec![m0::region::Region { dims: vec![(0, 63)] }],
                    may_mod: vec![write_region.clone()],
                    kill: vec![write_region.clone()],
                },
                (0, 1),
                &l,
            ),
        ];
        let analysis = spp_layer1_analyze_with_certs(&l, &certs, &Layer1Config::default());
        assert!(!analysis.edges.is_empty());
        assert_ne!(analysis.loop_kind, LoopKind::Doall);
    }

    #[test]
    fn a_certificate_for_another_loop_is_rejected_wholesale() {
        let l = carried_loop();
        let other = doall_loop();
        let mut c = cert(m0::certificate::Claim::None, (0, 1), &other);
        c.loop_hash = other.hash();
        let full = spp_layer1_analyze_full(&l, None, &[c], &Layer1Config::default());
        assert_eq!(full.rejected_certs, 1);
        assert_eq!(full.accepted_certs, 0);
        assert_eq!(full.errors.len(), 1);
        // The rejected certificate proves nothing, so the pre-pass still
        // applies and the loop is not Doall.
        assert_eq!(full.analysis.loop_kind, LoopKind::Unknown);
    }

    #[test]
    fn the_analysis_hash_is_the_loops_own_hash() {
        let l = carried_loop();
        let analysis = spp_layer1_analyze(&l, &Layer1Config::default());
        assert_eq!(analysis.loop_hash, l.hash());
    }

    #[test]
    fn the_stub_shim_keeps_the_stub_hash() {
        let stub = LoopStub::new(2);
        let analysis = spp_layer1_analyze_stub(&stub, &Layer1Config::default());
        assert_eq!(analysis.loop_hash, stub.hash);
        assert_eq!(analysis.loop_kind, LoopKind::Doall);
    }

    #[test]
    fn alias_info_is_populated_from_the_loop_bases() {
        let analysis = spp_layer1_analyze(&doall_loop(), &Layer1Config::default());
        // First-seen base order: the loop writes B before it reads A.
        assert_eq!(analysis.alias_info.no_alias, vec![("B".to_string(), "A".to_string())]);
        assert_eq!(
            analysis.alias_info.disjoint_arrays,
            vec![("B".to_string(), "A".to_string())]
        );
        assert!(analysis.alias_info.must_alias.is_empty());
    }

    #[test]
    fn effects_come_from_the_loop_body() {
        let analysis = spp_layer1_analyze(&doall_loop(), &Layer1Config::default());
        assert_eq!(analysis.effect_summary.reads, vec!["A".to_string()]);
        assert_eq!(analysis.effect_summary.writes, vec!["B".to_string()]);
        assert!(!analysis.effect_summary.unknown);
    }

    #[test]
    fn a_disabled_memory_model_is_unknown_not_parallelizable() {
        let mut config = Layer1Config::default();
        config.enable_memory_model = false;
        let analysis = spp_layer1_analyze(&doall_loop(), &config);
        assert_eq!(analysis.loop_kind, LoopKind::Unknown);
    }

    #[test]
    fn the_polyhedra_supplement_does_not_duplicate_claim_edges() {
        let l = carried_loop();
        let certs = [cert(m0::certificate::Claim::Exact(vec![1]), (0, 1), &l)];
        let analysis = spp_layer1_analyze_with_certs(&l, &certs, &Layer1Config::default());
        let exact = analysis
            .edges
            .iter()
            .filter(|e| matches!(e.dep_type, DependenceType::Exact(_)))
            .count();
        assert_eq!(exact, 1, "the same pair must not be reported twice");
    }

    #[test]
    fn a_reduction_loop_is_doall_with_a_reduction_recorded() {
        let l = Loop {
            depth: 1,
            ivs: vec![IV::new("i", 0, 64, 1)],
            body: vec![
                Access {
    array_length: None,
                    kind: AccessKind::Write,
                    base: "sum".into(),
                    index: vec![0],
                    elem_size: 8,
                    offset: OffsetValue::Const(0),
                    expr: None,
                    indirect: None,
                    guard: None,
                    range: None,
                    index_kind: IndexKind::Affine,
                },
                Access {
    array_length: None,
                    kind: AccessKind::Read,
                    base: "A".into(),
                    index: vec![1],
                    elem_size: 8,
                    offset: OffsetValue::Const(0),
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
            scalars: vec![
                m0::ir::ScalarVar { name: "i".into(), ty: m0::ir::ScalarTy::I64 },
                m0::ir::ScalarVar { name: "sum".into(), ty: m0::ir::ScalarTy::I64 },
            ],
            stmts: Some(vec![m0::ir::stmt::Stmt {
                id: 0,
                kind: m0::ir::stmt::StmtKind::Assign {
                    target: 1,
                    expr: m0::ir::stmt::ScalarExpr::Add(
                        Box::new(m0::ir::stmt::ScalarExpr::Scalar(1)),
                        Box::new(m0::ir::stmt::ScalarExpr::Scalar(0)),
                    ),
                },
            }]),
            atomics: vec![],
        };
        let analysis = spp_layer1_analyze(&l, &Layer1Config::default());
        assert!(!analysis.reductions.is_empty(), "sum += i is a reduction");
        assert_eq!(analysis.reductions[0].kind, ReductionKind::Sum);
        // Distinct bases (sum vs A) and no carried access-pair dependence.
        assert_eq!(analysis.loop_kind, LoopKind::Doall);
    }

    // --- end-to-end: real m0 fixture loops --------------------------------

    /// `m0/tests/loops/01_distance4.json`: `A[i] = A[i+4]`.
    const FIXTURE_DISTANCE4: &str = include_str!("../../../m0/tests/loops/01_distance4.json");

    /// `m0/tests/m2g_loops/g001.json`: `A[i] = A[(i << 1) + 1]`, whose
    /// accesses carry un-normalized surface expressions.
    const FIXTURE_G001: &str = include_str!("../../../m0/tests/m2g_loops/g001.json");

    fn fixture(json: &str) -> Loop {
        serde_json::from_str::<Loop>(json).expect("the m0 fixture parses as an m0::ir::Loop")
    }

    #[test]
    fn end_to_end_on_a_real_fixture_loop() {
        let loop_ = fixture(FIXTURE_DISTANCE4);
        assert!(loop_.validate().is_ok());
        let analysis = spp_layer1_analyze(&loop_, &Layer1Config::default());

        // The loop's identity is m0's own hash of the parsed loop.
        assert_eq!(analysis.loop_hash, loop_.hash());
        // Both accesses are A, and one of them writes: without a certificate
        // the pre-pass must report the pair rather than assume independence.
        assert!(!analysis.edges.is_empty(), "uncertified pairs are not dropped");
        assert!(analysis
            .edges
            .iter()
            .all(|e| matches!(e.dep_type, DependenceType::MayDepend)));
        // A carried dependence that nothing proved is Unknown — never Doall.
        assert_eq!(analysis.loop_kind, LoopKind::Unknown);
        assert_eq!(analysis.alias_info.must_alias, vec![("A".to_string(), "A".to_string())]);
        assert_eq!(analysis.effect_summary.reads, vec!["A".to_string()]);
        assert_eq!(analysis.effect_summary.writes, vec!["A".to_string()]);
    }

    #[test]
    fn end_to_end_on_a_fixture_with_surface_expressions() {
        // g001's accesses carry `expr` strings, so their indices are stale
        // placeholders: the non-affine analyzer must speak for them.
        let loop_ = fixture(FIXTURE_G001);
        let analysis = spp_layer1_analyze(&loop_, &Layer1Config::default());
        assert!(!analysis.non_affine_deps.is_empty());
        for d in &analysis.non_affine_deps {
            assert_ne!(d.dep_type, DependenceType::None);
        }
        assert_eq!(analysis.loop_kind, LoopKind::Unknown);
        // The same-base pair is not *also* reported as an affine MayDepend
        // edge: the non-affine analyzer owns it.
        assert!(analysis.edges.is_empty());
    }

    #[test]
    fn end_to_end_with_a_hand_built_certificate_round_trip() {
        // Build the m0 Certificate value in code, serialize it exactly as
        // m0-decide writes it, and read it back through the SPP reader — the
        // whole artifact path without needing the m0 binary.
        let loop_ = fixture(FIXTURE_DISTANCE4);
        let cert = Certificate {
            level: "M4".into(),
            loop_hash: loop_.hash(),
            pair: (0, 1),
            claim: m0::certificate::Claim::Exact(vec![-4]),
            witness: m0::certificate::Witness::IntSolution {
                i: vec![4],
                j: vec![0],
            },
            checker: "m0-check".into(),
        };
        let json = serde_json::to_string_pretty(&cert).unwrap();
        let bundle = parse_certificate_json(&json).expect("the serialized certificate parses");
        assert_eq!(bundle.len(), 1);

        let certs: Vec<Certificate> = bundle.certificates().into_iter().cloned().collect();
        let full = spp_layer1_analyze_full(&loop_, None, &certs, &Layer1Config::default());
        assert_eq!(full.accepted_certs, 1);
        assert_eq!(full.rejected_certs, 0);
        assert!(full.errors.is_empty());

        let analysis = &full.analysis;
        let exact = analysis
            .edges
            .iter()
            .find(|e| matches!(e.dep_type, DependenceType::Exact(_)))
            .expect("the Exact claim became an Exact edge");
        assert_eq!(exact.dep_type, DependenceType::Exact(vec![-4]));
        assert_eq!(exact.distance, vec![-4]);
        assert_eq!(exact.direction, vec![Direction::Lt]);
        assert_eq!(exact.level, 0);
        assert_eq!(exact.src, 0);
        assert_eq!(exact.dst, 1);
        // A backward carried dependence is Forall (RHS-first), not Doall.
        assert_eq!(analysis.loop_kind, LoopKind::Forall);
    }

    #[test]
    fn a_program_context_runs_the_real_alias_analyzer() {
        use crate::common::ipa::{Callee, Call, IpaExpr, IpaProgram, IpaStmt, Proc, ProcId, Slot};

        // main() { x = &g0; foo(x, x); } — foo's two parameters are fed the
        // same pointer, so the analyzer has real aliasing to find.
        let mut foo = Proc::new("foo", vec!["a".into(), "b".into()], vec![]);
        foo.stmts.push(IpaStmt::Assign {
            target: Slot::Local(0),
            value: IpaExpr::Read(Slot::Param(0)),
        });
        let mut main = Proc::new("main", vec![], vec!["x".into()]);
        main.stmts.push(IpaStmt::Assign {
            target: Slot::Local(0),
            value: IpaExpr::AddrOf(Slot::Global(0)),
        });
        main.stmts.push(IpaStmt::Call(Call {
            callee: Callee::Direct(ProcId(0)),
            args: vec![IpaExpr::Read(Slot::Local(0)), IpaExpr::Read(Slot::Local(0))],
            ret: None,
        }));
        let program = IpaProgram::new(vec!["A".into()], vec![foo, main], ProcId(1));

        let loop_ = doall_loop();
        let analysis =
            spp_layer1_analyze_with_program(&loop_, Some(&program), &Layer1Config::default());
        // The loop's own bases are still decided by base-name semantics.
        assert_eq!(analysis.alias_info.no_alias, vec![("B".to_string(), "A".to_string())]);
        assert_eq!(analysis.loop_kind, LoopKind::Doall);
    }

    #[test]
    fn no_program_context_uses_the_standalone_alias_pass() {
        let loop_ = doall_loop();
        let analysis = spp_layer1_analyze_with_program(&loop_, None, &Layer1Config::default());
        assert_eq!(analysis.alias_info.no_alias, vec![("B".to_string(), "A".to_string())]);
    }

    #[test]
    fn end_to_end_with_an_array_shaped_certificate_file() {
        // The `[decision_cert, evidence...]` shape m0-decide writes when
        // loop-level claims ride along.
        let loop_ = fixture(FIXTURE_DISTANCE4);
        let decision = Certificate {
            level: "M4".into(),
            loop_hash: loop_.hash(),
            pair: (0, 1),
            claim: m0::certificate::Claim::None,
            witness: m0::certificate::Witness::IntSolution { i: vec![0], j: vec![0] },
            checker: "m0-check".into(),
        };
        let evidence = Certificate {
            level: "Phase9a".into(),
            loop_hash: loop_.hash(),
            pair: (0, 1),
            claim: m0::certificate::Claim::TripCount {
                count: 1000,
                exit_value: 1000,
            },
            witness: m0::certificate::Witness::Phase5Evidence {
                loop_: Box::new(loop_.clone()),
            },
            checker: "m0-check".into(),
        };
        let json = serde_json::to_string(&vec![decision, evidence]).unwrap();
        let bundle = parse_certificate_json(&json).unwrap();
        assert_eq!(bundle.len(), 2);

        let certs: Vec<Certificate> = bundle.certificates().into_iter().cloned().collect();
        let full = spp_layer1_analyze_full(&loop_, None, &certs, &Layer1Config::default());
        assert_eq!(full.accepted_certs, 2);
        // The trip count is a fact, not an edge, and it does not certify the
        // pair — so the reverse pair still goes through the pre-pass.
        assert_eq!(full.analysis.edges.len(), 2);
        assert_eq!(full.facts.trip_counts.len(), 1);
        assert_eq!(full.facts.trip_counts[0].count, 1000);
        assert_eq!(full.analysis.loop_kind, LoopKind::Unknown);
    }

    // --- certificate-proven alias facts in the pipeline --------------------

    use m0::points::certificate::{AliasBasis, AliasClaim};
    use m0::points::fixpoint::{PtrBlock, PtrDecl, PtrProgram};

    /// A `MustAlias` certificate between two declared targets, witnessed by
    /// the pointer program that declares them.
    fn alias_cert(claim: AliasClaim, loop_: &Loop) -> Certificate {
        Certificate {
            level: "M10".into(),
            loop_hash: loop_.hash(),
            pair: (0, 1),
            claim: m0::certificate::Claim::Alias(claim),
            witness: m0::certificate::Witness::AliasEvidence {
                program: Box::new(PtrProgram::new(
                    vec![PtrDecl::target("A"), PtrDecl::target("B")],
                    0,
                    vec![PtrBlock::new(0, vec![], vec![])],
                )),
                basis: AliasBasis::PointsTo { block: 0 },
            },
            checker: "m0-check".into(),
        }
    }

    #[test]
    fn a_certified_must_alias_refutes_the_base_name_no_alias() {
        // Base names alone prove B and A are different arrays. A certificate
        // that proves they are the same storage takes precedence — and the
        // conservative pre-pass must then report the pair instead of dropping
        // it, or the loop would be classified Doall on a refuted fact.
        let l = doall_loop();
        let certs = [alias_cert(
            AliasClaim::MustAlias {
                pointer: m0::points::relation::VarId(0),
                target: m0::points::relation::VarId(1),
                block: 0,
            },
            &l,
        )];
        let full = spp_layer1_analyze_full(&l, None, &certs, &Layer1Config::default());
        assert_eq!(full.accepted_certs, 1);

        let info = &full.analysis.alias_info;
        assert!(info
            .must_alias
            .contains(&("A".to_string(), "B".to_string())));
        assert!(info.no_alias.is_empty(), "the refuted fact is gone");
        assert!(info.disjoint_arrays.is_empty());

        // Both ordered pairs are now reported, so nothing licenses Doall.
        assert_eq!(full.analysis.edges.len(), 2);
        assert_eq!(full.analysis.loop_kind, LoopKind::Unknown);
    }

    #[test]
    fn a_certified_no_alias_confirms_the_base_name_fact() {
        // The syntactic fact survives, now witnessed — and the loop stays a
        // Doall, because a proved no-alias is what the base names already said.
        let l = doall_loop();
        let certs = [alias_cert(
            AliasClaim::NoAlias {
                p: m0::points::relation::VarId(0),
                q: m0::points::relation::VarId(1),
                block: 0,
            },
            &l,
        )];
        let full = spp_layer1_analyze_full(&l, None, &certs, &Layer1Config::default());
        assert_eq!(
            full.analysis.alias_info.no_alias,
            vec![("B".to_string(), "A".to_string())]
        );
        assert_eq!(
            full.analysis.alias_info.disjoint_arrays,
            vec![("B".to_string(), "A".to_string())]
        );
        assert_eq!(full.analysis.loop_kind, LoopKind::Doall);
    }

    #[test]
    fn a_certified_may_alias_keeps_the_pair_reported() {
        // A certificate proving A and B *may* be the same storage refutes the
        // base-name reading exactly as a must-alias does: the pair must be
        // reported, or a loop whose two accesses may collide would be
        // classified Doall on a refuted fact.
        let l = doall_loop();
        let certs = [alias_cert(
            AliasClaim::MayAlias {
                p: m0::points::relation::VarId(0),
                q: m0::points::relation::VarId(1),
                block: 0,
            },
            &l,
        )];
        let full = spp_layer1_analyze_full(&l, None, &certs, &Layer1Config::default());
        assert_eq!(full.accepted_certs, 1);

        let info = &full.analysis.alias_info;
        assert!(info
            .may_alias
            .contains(&("A".to_string(), "B".to_string())));
        assert!(info.no_alias.is_empty(), "the refuted fact is gone");

        // Both ordered pairs are now reported, so nothing licenses Doall.
        assert_eq!(full.analysis.edges.len(), 2);
        assert_eq!(full.analysis.loop_kind, LoopKind::Unknown);
    }

    #[test]
    fn a_certified_may_alias_about_other_names_changes_nothing() {
        // The certificate relates A to a name the loop never touches: it
        // refutes no base-name fact, so the loop stays a Doall.
        let l = doall_loop();
        let certs = [Certificate {
            level: "M10".into(),
            loop_hash: l.hash(),
            pair: (0, 1),
            claim: m0::certificate::Claim::Alias(AliasClaim::MayAlias {
                p: m0::points::relation::VarId(0),
                q: m0::points::relation::VarId(1),
                block: 0,
            }),
            witness: m0::certificate::Witness::AliasEvidence {
                program: Box::new(PtrProgram::new(
                    vec![PtrDecl::target("A"), PtrDecl::target("Z")],
                    0,
                    vec![PtrBlock::new(0, vec![], vec![])],
                )),
                basis: AliasBasis::PointsTo { block: 0 },
            },
            checker: "m0-check".into(),
        }];
        let full = spp_layer1_analyze_full(&l, None, &certs, &Layer1Config::default());
        assert_eq!(full.accepted_certs, 1);
        // The fact names a base the loop does not touch, so nothing is merged
        // and the pre-pass still proves the pair independent.
        assert!(full.analysis.alias_info.may_alias.is_empty());
        assert_eq!(
            full.analysis.alias_info.no_alias,
            vec![("B".to_string(), "A".to_string())]
        );
        assert!(full.analysis.edges.is_empty());
        assert_eq!(full.analysis.loop_kind, LoopKind::Doall);
    }

    // --- call effects in the pipeline --------------------------------------

    use m0::ipa::certificate::IpaClaim;

    /// `for (i = 0; i < 8; i++) { read A; foo(); }`
    fn calling_loop(callee: &str) -> Loop {
        Loop {
            depth: 1,
            ivs: vec![IV::new("i", 0, 8, 1)],
            body: vec![Access {
    array_length: None,
                kind: AccessKind::Read,
                base: "A".into(),
                index: vec![1],
                elem_size: 8,
                offset: OffsetValue::Const(0),
                expr: None,
                indirect: None,
                guard: None,
                range: None,
                index_kind: IndexKind::Affine,
            }],
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![m0::ir::ScalarVar { name: "i".into(), ty: m0::ir::ScalarTy::I64 }],
            stmts: Some(vec![m0::ir::stmt::Stmt {
                id: 0,
                kind: m0::ir::stmt::StmtKind::Call {
                    callee: callee.into(),
                    args: vec![],
                    ret: None,
                },
            }]),
            atomics: vec![],
        }
    }

    /// A certified `IpaClaim::Summary` for `foo`, witnessed by a program that
    /// declares `foo` reading global A and writing global B.
    fn summary_cert(loop_: &Loop) -> Certificate {
        use m0::ipa::program::{IpaProgram, Proc, ProcId, Slot};
        Certificate {
            level: "M11".into(),
            loop_hash: loop_.hash(),
            pair: (0, 1),
            claim: m0::certificate::Claim::Interprocedural(IpaClaim::Summary {
                proc: ProcId(0),
                read: vec![Slot::Global(0)],
                write: vec![Slot::Global(1)],
            }),
            witness: m0::certificate::Witness::IpaEvidence {
                program: Box::new(IpaProgram::new(
                    vec!["A".into(), "B".into()],
                    vec![Proc::new("foo", vec![], vec![])],
                    ProcId(0),
                )),
            },
            checker: "m0-check".into(),
        }
    }

    #[test]
    fn certified_call_summaries_reach_the_loops_effects() {
        let l = calling_loop("foo");
        let analysis = spp_layer1_analyze_with_certs(
            &l,
            &[summary_cert(&l)],
            &Layer1Config::default(),
        );
        // The call's effects are proved, so the loop is not unknown, and the
        // callee's global write shows up as one of the loop's own.
        assert!(!analysis.effect_summary.unknown);
        assert_eq!(analysis.effect_summary.reads, vec!["A".to_string()]);
        assert_eq!(analysis.effect_summary.writes, vec!["B".to_string()]);
    }

    /// `main() { foo(); }` with `foo` reading global A and writing global B.
    fn call_graph_program() -> crate::common::ipa::IpaProgram {
        use crate::common::ipa::{Callee, Call, IpaExpr, IpaProgram, IpaStmt, Proc, ProcId, Slot};
        let mut foo = Proc::new("foo", vec![], vec![]);
        foo.stmts.push(IpaStmt::Assign {
            target: Slot::Global(1),
            value: IpaExpr::Read(Slot::Global(0)),
        });
        let mut main = Proc::new("main", vec![], vec![]);
        main.stmts.push(IpaStmt::Call(Call {
            callee: Callee::Direct(ProcId(0)),
            args: vec![],
            ret: None,
        }));
        IpaProgram::new(vec!["A".into(), "B".into()], vec![foo, main], ProcId(1))
    }

    #[test]
    fn call_graph_effects_let_a_calling_loop_be_classified() {
        let l = calling_loop("foo");
        // Without the program the call's effects are unknown, and an
        // unanalyzable memory model is never parallelizable.
        let without = spp_layer1_analyze(&l, &Layer1Config::default());
        assert!(without.effect_summary.unknown);
        assert_eq!(without.loop_kind, LoopKind::Unknown);

        // With it, the call graph derives them and the loop is a Doall.
        let with = spp_layer1_analyze_with_program(
            &l,
            Some(&call_graph_program()),
            &Layer1Config::default(),
        );
        assert!(!with.effect_summary.unknown);
        assert_eq!(with.effect_summary.reads, vec!["A".to_string()]);
        assert_eq!(with.effect_summary.writes, vec!["B".to_string()]);
        assert_eq!(with.loop_kind, LoopKind::Doall);
    }

    // --- structured non-affine facts in the pipeline -----------------------

    use crate::layer1::non_affine::NonAffinePattern;

    #[test]
    fn structured_non_affine_facts_reach_the_pipeline() {
        // A[i % 16] = A[i % 16]: a periodic pattern with exact bounds on both
        // sides, so the pair is runtime-checkable rather than opaque.
        let l = Loop {
            depth: 1,
            ivs: vec![IV::new("i", 0, 64, 1)],
            body: vec![
                Access {
    array_length: None,
                    kind: AccessKind::Write,
                    base: "A".into(),
                    index: vec![1],
                    elem_size: 8,
                    offset: OffsetValue::Const(0),
                    expr: None,
                    indirect: None,
                    guard: None,
                    range: Some(m0::ir::RangeExpr::Mod { iv: 0, modulus: 16 }),
                    index_kind: IndexKind::Affine,
                },
                Access {
    array_length: None,
                    kind: AccessKind::Read,
                    base: "A".into(),
                    index: vec![1],
                    elem_size: 8,
                    offset: OffsetValue::Const(0),
                    expr: None,
                    indirect: None,
                    guard: None,
                    range: Some(m0::ir::RangeExpr::Mod { iv: 0, modulus: 16 }),
                    index_kind: IndexKind::Affine,
                },
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![],
            stmts: None,
            atomics: vec![],
        };
        let full = spp_layer1_analyze_full(&l, None, &[], &Layer1Config::default());

        assert_eq!(full.non_affine_facts.len(), 2);
        for fact in &full.non_affine_facts {
            assert_eq!(fact.pattern, NonAffinePattern::Periodic { iv: 0, period: 16 });
            let range = fact.range.as_ref().expect("a modulus is an exact bound");
            assert_eq!((range.lo, range.hi), (0, 15));
        }
        assert_eq!(full.non_affine_pair_facts.len(), 2);
        assert_eq!(full.non_affine_pair_facts[0].disjoint, crate::layer1::non_affine::DisjointResult::Overlapping);

        // The dependences are the pair facts mapped onto the vocabulary.
        assert_eq!(full.analysis.non_affine_deps.len(), 2);
        for d in &full.analysis.non_affine_deps {
            assert!(
                matches!(d.dep_type, DependenceType::RuntimeCheckable { .. }),
                "a bounded non-affine pair is checkable"
            );
        }
        // A runtime-checkable loop is Dopar, not Unknown.
        assert_eq!(full.analysis.loop_kind, LoopKind::Dopar);
    }

    // --- classification known-answer tests (audit A.2) ---------------------
    //
    // The ladder in `classify_loop_kind`'s doc comment, pinned shape by shape.
    // These build the classification inputs directly — the edge set, the
    // non-affine dependences and the memory-model verdict — so every rung is
    // exercised on its own, without the certificate machinery that produces
    // those inputs in the pipeline. The pipeline-level tests above cover the
    // production path; these cover the decision table itself.

    /// A dependence edge with an explicit level / distance / direction.
    fn kat_edge(
        dep_type: DependenceType,
        level: usize,
        distance: Vec<i64>,
        direction: Vec<Direction>,
    ) -> DependenceEdge {
        DependenceEdge {
            src: 0,
            dst: 1,
            dep_type,
            level,
            distance,
            direction,
        }
    }

    /// An `Exact` edge whose direction vector is derived from its distance,
    /// the way `cert::map_claim` builds one.
    fn kat_exact(distance: Vec<i64>) -> DependenceEdge {
        let direction = distance.iter().map(|&d| Direction::of_delta(d)).collect();
        let level = distance.iter().position(|&d| d != 0).unwrap_or(distance.len());
        kat_edge(DependenceType::Exact(distance.clone()), level, distance, direction)
    }

    /// A non-affine dependence, the other input the ladder reads.
    fn kat_non_affine(dep_type: DependenceType) -> NonAffineDependence {
        NonAffineDependence {
            src: 2,
            dst: 3,
            dep_type,
            runtime_check: None,
        }
    }

    fn runtime_checkable() -> DependenceType {
        DependenceType::RuntimeCheckable {
            test: RuntimeTest::RangeCheck {
                base: "A".into(),
                lo: 0,
                hi: 63,
            },
        }
    }

    // ---- rung 6: nothing left → Doall ------------------------------------

    #[test]
    fn kat_no_edges_and_a_clean_memory_model_is_doall() {
        // Shape 1. No dependence of any kind and a parallelizable memory
        // model: the only rung that can fire is the last one.
        assert_eq!(
            classify_loop_kind(&[], &[], ParallelizationResult::Parallelizable),
            LoopKind::Doall
        );
    }

    #[test]
    fn kat_a_proved_absent_dependence_is_not_carried() {
        // The `Claim::None` shape: the level is the nest depth and there is no
        // distance vector, so `level < distance.len()` is false. A proved
        // independent pair must not read as carried.
        let none_edge = kat_edge(DependenceType::None, 1, vec![], vec![]);
        assert_eq!(
            classify_loop_kind(&[none_edge], &[], ParallelizationResult::Parallelizable),
            LoopKind::Doall
        );
        // The predicate is about the distance vector's ARITY, not its
        // contents: a level outside a 1-component vector is not carried
        // either, however nonzero that component is.
        let outside = kat_edge(DependenceType::Exact(vec![1]), 2, vec![1], vec![Direction::Gt]);
        assert_eq!(
            classify_loop_kind(&[outside], &[], ParallelizationResult::Parallelizable),
            LoopKind::Doall
        );
    }

    // ---- rung 3: carried → Forall / Sequential ----------------------------

    #[test]
    fn kat_a_single_forward_carried_exact_edge_is_sequential() {
        // Shape 2. `A[i] = A[i-1] + 1`: distance 1 at level 0, a forward
        // carried dependence. RHS-first cannot help a forward dependence.
        assert_eq!(
            classify_loop_kind(&[kat_exact(vec![1])], &[], ParallelizationResult::Parallelizable),
            LoopKind::Sequential
        );
    }

    #[test]
    fn kat_a_single_backward_carried_exact_edge_is_forall() {
        // The mirror shape: distance -1 is backward, so RHS-first is a real
        // strategy and the rung says Forall.
        assert_eq!(
            classify_loop_kind(&[kat_exact(vec![-1])], &[], ParallelizationResult::Parallelizable),
            LoopKind::Forall
        );
    }

    #[test]
    fn kat_a_carried_edge_with_no_direction_vector_is_sequential_not_forall() {
        // A carried distance with no direction evidence at all: `all_backward`
        // and `all_forward` both require a NON-EMPTY direction vector, so
        // neither pure branch fires and the rung falls to Sequential. Forall
        // is never claimed without direction evidence.
        let no_direction = kat_edge(DependenceType::Exact(vec![-1]), 0, vec![-1], vec![]);
        assert_eq!(
            classify_loop_kind(&[no_direction], &[], ParallelizationResult::Parallelizable),
            LoopKind::Sequential
        );
    }

    #[test]
    fn kat_a_carried_edge_with_a_zero_distance_is_sequential() {
        // Shape 3, first reading. A distance-0 edge whose level sits inside
        // the distance vector (level 0 of `[0]`): the direction vector is all
        // `Eq`, so it is simultaneously "all backward" and "all forward". The
        // rung requires `all_backward && !all_forward`, so the tie breaks to
        // Sequential — the conservative side, never Forall.
        let self_edge = kat_edge(
            DependenceType::Exact(vec![0]),
            0,
            vec![0],
            vec![Direction::Eq],
        );
        assert_eq!(self_edge.level, 0, "level 0 sits inside the 1-component vector");
        assert_eq!(
            classify_loop_kind(&[self_edge], &[], ParallelizationResult::Parallelizable),
            LoopKind::Sequential
        );
    }

    #[test]
    fn kat_an_all_zero_distance_vector_is_loop_independent_not_carried() {
        // Shape 3, second reading — and the one the real pipeline produces.
        // m0's own `dependence_level` returns `distance.len()` when every
        // component is zero ("the dependence is loop-independent"), so the
        // level sits OUTSIDE the vector and the edge is not carried: a
        // same-iteration dependence does not serialize the loop.
        let independent = kat_exact(vec![0]);
        assert_eq!(
            independent.level,
            independent.distance.len(),
            "an all-zero distance vector carries at no level"
        );
        assert_eq!(
            classify_loop_kind(&[independent], &[], ParallelizationResult::Parallelizable),
            LoopKind::Doall
        );
    }

    #[test]
    fn kat_a_dependence_carried_only_at_an_inner_level_is_still_sequential() {
        // Shape 4. A two-level nest whose dependence is carried at the inner
        // level only (`[0, 1]`, leftmost nonzero at index 1). The outer level
        // is individually parallelizable, but `classify_loop_kind` emits ONE
        // kind for the whole nest and has no per-level output, so the carried
        // dependence still makes the nest Sequential. (Per-level parallelism
        // is a Layer 2 transformation question, not a classification one.)
        assert_eq!(
            classify_loop_kind(&[kat_exact(vec![0, 1])], &[], ParallelizationResult::Parallelizable),
            LoopKind::Sequential
        );
        // The same dependence carried at the outer level only.
        assert_eq!(
            classify_loop_kind(&[kat_exact(vec![1, 0])], &[], ParallelizationResult::Parallelizable),
            LoopKind::Sequential
        );
    }

    #[test]
    fn kat_mixed_carried_directions_are_sequential_not_forall() {
        // One backward and one forward carried dependence: RHS-first helps one
        // and hurts the other, so the rung cannot claim Forall.
        let backward = kat_exact(vec![-1]);
        let forward = kat_exact(vec![1]);
        assert_eq!(
            classify_loop_kind(&[backward, forward], &[], ParallelizationResult::Parallelizable),
            LoopKind::Sequential
        );
    }

    // ---- rung 4: undecided → Unknown -------------------------------------

    #[test]
    fn kat_parametric_conditional_and_unknown_edges_are_undecided() {
        // Shape 9, the rest of the undecided vocabulary. `MayDepend` is
        // covered at pipeline level above; these three are not.
        for dep_type in [
            DependenceType::Parametric("n - 1".into()),
            DependenceType::Conditional("i < n".into()),
            DependenceType::Unknown,
        ] {
            assert_eq!(
                classify_loop_kind(
                    &[kat_edge(dep_type.clone(), 0, vec![], vec![])],
                    &[],
                    ParallelizationResult::Parallelizable
                ),
                LoopKind::Unknown,
                "{:?} must be undecided",
                dep_type
            );
        }
    }

    #[test]
    fn kat_an_undecided_non_affine_dependence_is_unknown() {
        // The non-affine half of the undecided test: a pair the gray-zone
        // analyzer could not bound is `MayDepend` in `non_affine_deps`, and
        // the ladder reads that list too.
        assert_eq!(
            classify_loop_kind(&[], &[kat_non_affine(DependenceType::MayDepend)], ParallelizationResult::Parallelizable),
            LoopKind::Unknown
        );
        assert_eq!(
            classify_loop_kind(
                &[],
                &[kat_non_affine(DependenceType::Parametric("n".into()))],
                ParallelizationResult::Parallelizable
            ),
            LoopKind::Unknown
        );
    }

    #[test]
    fn kat_an_undecided_edge_outranks_a_runtime_check() {
        // Rung order: 4 before 5. An unresolved pair is never licensed by a
        // check on a different pair.
        let may = kat_edge(DependenceType::MayDepend, 0, vec![], vec![]);
        let checkable = kat_edge(runtime_checkable(), 0, vec![1], vec![Direction::Gt]);
        assert_eq!(
            classify_loop_kind(&[may, checkable], &[], ParallelizationResult::Parallelizable),
            LoopKind::Unknown
        );
    }

    // ---- rung 5: runtime-checkable → Dopar -------------------------------

    #[test]
    fn kat_a_runtime_checkable_edge_is_dopar() {
        // Shape 8. Nothing undecided and nothing carried: the check licenses
        // the parallel version.
        assert_eq!(
            classify_loop_kind(
                &[kat_edge(runtime_checkable(), 0, vec![1], vec![Direction::Gt])],
                &[],
                ParallelizationResult::Parallelizable
            ),
            LoopKind::Dopar
        );
    }

    #[test]
    fn kat_a_runtime_checkable_non_affine_dependence_is_dopar() {
        // The same rung reached through the non-affine list rather than the
        // edge list — the shape `structured_non_affine_facts_reach_the_pipeline`
        // produces end to end.
        assert_eq!(
            classify_loop_kind(&[], &[kat_non_affine(runtime_checkable())], ParallelizationResult::Parallelizable),
            LoopKind::Dopar
        );
    }

    // ---- rung 2: must-depend → Sequential ---------------------------------

    #[test]
    fn kat_a_must_depend_edge_is_sequential_and_outranks_a_runtime_check() {
        // Rung order: 2 before 5. A must-depend is serial by definition, and
        // no check on another pair changes that.
        let must = kat_edge(DependenceType::MustDepend, 0, vec![], vec![]);
        let checkable = kat_edge(runtime_checkable(), 0, vec![1], vec![Direction::Gt]);
        assert_eq!(
            classify_loop_kind(&[must, checkable], &[], ParallelizationResult::Parallelizable),
            LoopKind::Sequential
        );
    }

    #[test]
    fn kat_a_must_depend_outranks_a_carried_dependence() {
        // Rung order: 2 before 3, and the only shape that separates them. A
        // backward carried dependence alone is `Forall`; a must-depend
        // alongside it is serial by definition, so rung 2 must fire first and
        // the answer is `Sequential`. (Swapping the two rungs turns this into
        // `Forall` — which is why this test exists.)
        let must = kat_edge(DependenceType::MustDepend, 0, vec![], vec![]);
        let backward = kat_exact(vec![-1]);
        assert_eq!(
            classify_loop_kind(&[backward.clone()], &[], ParallelizationResult::Parallelizable),
            LoopKind::Forall,
            "control: the backward carried dependence alone is Forall"
        );
        assert_eq!(
            classify_loop_kind(&[must, backward], &[], ParallelizationResult::Parallelizable),
            LoopKind::Sequential
        );
    }

    #[test]
    fn kat_a_carried_dependence_claim_edge_is_sequential_and_outranks_an_undecided_pair() {
        // The B.2 shape (the §9.5 amendment, docs/stubs.md): m0's F-1
        // uniqueness gate withdraws `Claim::Exact` from a pair whose distance
        // SET is non-unique and emits `Claim::CarriedDependence` instead, and
        // `cert::map_claim` turns that claim into exactly this edge —
        // `MustDepend`, level 0, no distance, no direction. Rung 2 fires, so
        // the loop is Sequential: never Doall, never Dopar.
        let claim_edge = kat_edge(DependenceType::MustDepend, 0, vec![], vec![]);
        assert_eq!(
            classify_loop_kind(&[claim_edge], &[], ParallelizationResult::Parallelizable),
            LoopKind::Sequential
        );
        // The reachable corpus shape: the certified ordered pair beside the
        // reverse pair the conservative pre-pass leaves MayDepend. Rung 2
        // outranks rung 4, so the answer is the honest Sequential rather than
        // a guessed Unknown — and the edge's empty distance vector means the
        // carried rung never reads a level out of it either.
        let undecided = kat_edge(DependenceType::MayDepend, 0, vec![], vec![]);
        assert_eq!(
            classify_loop_kind(
                &[kat_edge(DependenceType::MustDepend, 0, vec![], vec![]), undecided],
                &[],
                ParallelizationResult::Parallelizable
            ),
            LoopKind::Sequential
        );
    }

    // ---- reduction / recurrence edges ------------------------------------

    #[test]
    fn kat_a_reduction_edge_does_not_block_doall() {
        // Shape 5. A recognized reduction is parallelizable — the partial
        // states are private — so a `Reduction` edge must not push the loop
        // off the Doall rung. (The pipeline records reductions as
        // `ReductionInfo`, never as edges; this pins the vocabulary's
        // behavior for a caller that does carry one.)
        let reduction = kat_edge(
            DependenceType::Reduction {
                op: ReductionKind::Sum,
                var: 0,
            },
            0,
            vec![],
            vec![],
        );
        assert_eq!(
            classify_loop_kind(&[reduction], &[], ParallelizationResult::Parallelizable),
            LoopKind::Doall
        );
    }

    #[test]
    fn kat_a_recurrence_edge_does_not_block_doall() {
        // Shape 6. Same reading for a recognized recurrence: a prefix scan is
        // parallelizable as a scan, so the edge does not serialize the loop.
        let recurrence = kat_edge(
            DependenceType::Recurrence {
                scan_type: ScanType::Inclusive,
                var: 0,
            },
            0,
            vec![],
            vec![],
        );
        assert_eq!(
            classify_loop_kind(&[recurrence], &[], ParallelizationResult::Parallelizable),
            LoopKind::Doall
        );
    }

    // ---- rung 1: memory model --------------------------------------------

    #[test]
    fn kat_an_unanalyzed_memory_model_is_unknown_never_doall() {
        // Shape 7. An unknown effect (io / blocking / atomic / unknown) makes
        // the memory model `Unknown`, and rung 1 fires before the edge set is
        // even read — so a loop with NO dependences at all is still not Doall.
        assert_eq!(
            classify_loop_kind(&[], &[], ParallelizationResult::Unknown),
            LoopKind::Unknown
        );
        // ... even with a runtime check offering to rescue it.
        assert_eq!(
            classify_loop_kind(
                &[kat_edge(runtime_checkable(), 0, vec![1], vec![Direction::Gt])],
                &[],
                ParallelizationResult::Unknown
            ),
            LoopKind::Unknown
        );
    }

    #[test]
    fn kat_a_memory_model_race_or_fence_is_sequential_and_outranks_carried() {
        // Shape 11. Rung order: 1 before 3. `DataRace` and
        // `RequiresSeqCstFence` are never produced by this build's memory
        // model (the IR records no orderings), but the ladder names them and
        // they must beat a carried dependence, not lose to it.
        for mem in [
            ParallelizationResult::DataRace,
            ParallelizationResult::RequiresSeqCstFence,
        ] {
            assert_eq!(
                classify_loop_kind(&[kat_exact(vec![1])], &[], mem),
                LoopKind::Sequential,
                "{:?} must outrank a carried dependence",
                mem
            );
            assert_eq!(
                classify_loop_kind(
                    &[kat_edge(runtime_checkable(), 0, vec![1], vec![Direction::Gt])],
                    &[],
                    mem
                ),
                LoopKind::Sequential,
                "{:?} must outrank a runtime check",
                mem
            );
        }
    }

    // ---- rung 3 vs rung 5: a carried dependence is never Dopar -----------

    #[test]
    fn kat_a_carried_dependence_outranks_an_unrelated_runtime_check() {
        // Shape 12. A proved carried dependence plus a runtime check on a
        // DIFFERENT pair. The check is per-pair, so it cannot rescue this
        // dependence, and rung 3 fires: Sequential. (Before the A.2 fix the
        // `!has_runtime_checkable` guard let the unrelated check suppress
        // rung 3 entirely and the loop was classified Dopar — the unsound
        // claim the ladder's own doc rules out.)
        let carried = kat_exact(vec![1]);
        let checkable = kat_edge(runtime_checkable(), 0, vec![1], vec![Direction::Gt]);
        assert_eq!(
            classify_loop_kind(&[carried, checkable], &[], ParallelizationResult::Parallelizable),
            LoopKind::Sequential
        );
    }

    #[test]
    fn kat_a_carried_dependence_outranks_an_unrelated_checkable_non_affine_pair() {
        // The same precedence through the reachable pipeline shape: a
        // certified carried Exact edge on one same-base pair plus a bounded
        // non-affine pair on another. The non-affine pair is runtime-checkable
        // and says nothing about the carried pair.
        let carried = kat_exact(vec![1]);
        assert_eq!(
            classify_loop_kind(
                &[carried],
                &[kat_non_affine(runtime_checkable())],
                ParallelizationResult::Parallelizable
            ),
            LoopKind::Sequential
        );
    }

    // ---- step 5.5 refutation, pair-scoped ---------------------------------

    /// `A[i] = A[i+1000] + A[i-1]` — three same-base accesses: the write's box
    /// [0,63] is disjoint from the [1000,1063] read but overlaps the [0,62]
    /// read.
    fn three_access_disjoint_loop() -> Loop {
        Loop {
            depth: 1,
            ivs: vec![IV::new("i", 0, 64, 1)],
            body: vec![
                Access {
    array_length: None,
                    kind: AccessKind::Write,
                    base: "A".into(),
                    index: vec![1],
                    elem_size: 8,
                    offset: OffsetValue::Const(0),
                    expr: None,
                    indirect: None,
                    guard: None,
                    range: None,
                    index_kind: IndexKind::Affine,
                },
                Access {
    array_length: None,
                    kind: AccessKind::Read,
                    base: "A".into(),
                    index: vec![1],
                    elem_size: 8,
                    offset: OffsetValue::Const(1000),
                    expr: None,
                    indirect: None,
                    guard: None,
                    range: None,
                    index_kind: IndexKind::Affine,
                },
                Access {
    array_length: None,
                    kind: AccessKind::Read,
                    base: "A".into(),
                    index: vec![1],
                    elem_size: 8,
                    offset: OffsetValue::Const(-1),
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

    /// Per-access `ArrayRegion` facts for `three_access_disjoint_loop` plus the
    /// consistent `FunctionSummary` that licenses them.
    fn three_access_region_certs(l: &Loop) -> Vec<Certificate> {
        let write_region = m0::region::Region { dims: vec![(0, 63)] };
        let far_read = m0::region::Region { dims: vec![(1000, 1063)] };
        let near_read = m0::region::Region { dims: vec![(0, 62)] };
        vec![
            cert(
                m0::certificate::Claim::ArrayRegion {
                    access: 0,
                    region: write_region.clone(),
                },
                (0, 1),
                l,
            ),
            cert(
                m0::certificate::Claim::ArrayRegion {
                    access: 1,
                    region: far_read.clone(),
                },
                (0, 1),
                l,
            ),
            cert(
                m0::certificate::Claim::ArrayRegion {
                    access: 2,
                    region: near_read.clone(),
                },
                (0, 1),
                l,
            ),
            cert(
                m0::certificate::Claim::FunctionSummary {
                    func: format!("loop:{}", l.hash()),
                    // may_use = every access's region (read and write),
                    // may_mod = kill = the write's region — m0's own rule.
                    may_use: vec![write_region.clone(), far_read, near_read],
                    may_mod: vec![write_region.clone()],
                    kill: vec![write_region],
                },
                (0, 1),
                l,
            ),
        ]
    }

    #[test]
    fn a_region_refutation_is_pair_scoped_not_loop_scoped() {
        // Shape 10. Certified disjoint boxes refute the MayDepend edges of the
        // pairs they separate — and ONLY those. The write/read pair whose
        // boxes overlap keeps its edge, so the loop stays Unknown rather than
        // being promoted to Doall on the strength of the other pair.
        let l = three_access_disjoint_loop();
        let analysis = spp_layer1_analyze_with_certs(
            &l,
            &three_access_region_certs(&l),
            &Layer1Config::default(),
        );
        let pairs: Vec<(usize, usize)> = analysis.edges.iter().map(|e| (e.src, e.dst)).collect();
        assert!(
            !pairs.contains(&(0, 1)) && !pairs.contains(&(1, 0)),
            "the disjoint write/far-read pairs must be refuted, got {:?}",
            pairs
        );
        assert!(
            pairs.contains(&(0, 2)) && pairs.contains(&(2, 0)),
            "the overlapping write/near-read pairs must survive, got {:?}",
            pairs
        );
        assert_eq!(analysis.loop_kind, LoopKind::Unknown);
    }
}
