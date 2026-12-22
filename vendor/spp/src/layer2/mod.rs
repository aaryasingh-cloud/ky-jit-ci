//! SPP Layer 2 — Parallel Version Generation
//!
//! Every loop generates a lattice of versions, not a fixed A/B/C/D.
//! Versions are parameterized by which assumptions are checked.
//! Includes full transformation catalog from Wolfe Ch. 9.

pub mod emit;
pub mod autotuner;
pub mod runtime;

use crate::layer1::types::{
    DependenceAnalysis, DependenceEdge, DependenceType, Direction, LoopKind, ParallelizationResult,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

// Re-export HardwareModel for external use
pub use crate::layer3::HardwareModel;

/// A version in the version lattice
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Version {
    pub id: String,
    pub assumptions_checked: Vec<String>,
    pub guards: Vec<String>,
    pub dispatch_cost: u64, // Estimated cycles
    pub code: String,       // LLVM IR or similar
    pub transformation_sequence: Vec<Transformation>,
    pub loop_kind: LoopKind,
}

/// A loop transformation with its legality proof
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Transformation {
    pub kind: TransformationKind,
    pub params: TransformationParams,
    pub legality_proof: LegalityProof,
}

/// Types of loop transformations (Wolfe Ch. 9)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum TransformationKind {
    StatementReordering,
    Unswitching,
    LoopPeeling,
    IndexSetSplitting,
    ScalarExpansion,
    LoopFusion,
    LoopAlignment,
    LoopFission,
    LoopReversal,
    LoopInterchanging,
    LoopSkewing,
    LinearLoopTransform,
    StripMining,
    LoopTiling,
    CircularLoopSkewing,
    Striping,
    LoopCollapsing,
    LoopCoalescing,
    ProcedureInlining,
    LoopEmbedding,
    LoopExtraction,
}

/// Parameters for each transformation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum TransformationParams {
    StatementReordering { order: Vec<usize> },
    Unswitching { test_expr: String, loop_level: usize },
    LoopPeeling { iterations: usize, peel_first: bool },
    IndexSetSplitting { split_point: i64 },
    ScalarExpansion { scalar_name: String, array_name: String },
    LoopFusion { first_loop: String, second_loop: String, alignment: i64 },
    LoopAlignment { m: i64 },
    LoopFission { scc_partition: Vec<Vec<usize>> },
    LoopReversal { step: i64 },
    LoopInterchanging { loop1: usize, loop2: usize },
    LoopSkewing { factor: i64, outer_loop: usize, inner_loop: usize },
    LinearLoopTransform { matrix: Vec<Vec<i64>> },
    StripMining { strip_size: i64 },
    LoopTiling { tile_sizes: Vec<i64>, tile_offsets: Vec<i64> },
    CircularLoopSkewing { modulus: i64 },
    Striping { strip_size: i64 },
    LoopCollapsing { outer_loop: usize, inner_loop: usize },
    LoopCoalescing { outer_loop: usize, inner_loop: usize },
    ProcedureInlining { callee: String },
    LoopEmbedding { caller_loop: String, callee: String },
    LoopExtraction { loop_name: String, callee: String },
}

/// Legality proof for a transformation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LegalityProof {
    pub is_legal: bool,
    pub violated_dependences: Vec<DependenceEdge>,
    pub condition: String,
    pub proof_obligations: Vec<String>,
}

/// Version lattice generator
pub struct VersionLatticeGenerator;

impl VersionLatticeGenerator {
    /// Generate version lattice from dependence analysis
    pub fn generate(analysis: &DependenceAnalysis) -> Vec<Version> {
        let mut versions = Vec::new();

        // Version A: All static assumptions checked
        if let Some(v) = Self::generate_version_a(analysis) {
            versions.push(v);
        }

        // Version B: Runtime checks for failed static proofs
        if let Some(v) = Self::generate_version_b(analysis) {
            versions.push(v);
        }

        // Version C: Speculative versions
        if let Some(v) = Self::generate_version_c(analysis) {
            versions.push(v);
        }

        // Version D: Serial fallback (always available)
        versions.push(Self::generate_version_d(analysis));

        versions
    }

    /// Version A: All static proofs succeed
    fn generate_version_a(analysis: &DependenceAnalysis) -> Option<Version> {
        let can_static = analysis.edges.iter().all(|e| {
            matches!(
                e.dep_type,
                DependenceType::Exact(_) | DependenceType::None | DependenceType::Bounded(_)
            )
        }) && analysis.non_affine_deps.is_empty();

        if !can_static {
            return None;
        }

        let transformations = Self::compute_transformations_for_static(analysis);

        Some(Version {
            id: "A".into(),
            assumptions_checked: vec!["all_static".into()],
            guards: vec![],
            dispatch_cost: 0,
            code: String::new(), // Filled by codegen
            transformation_sequence: transformations,
            loop_kind: analysis.loop_kind.clone(),
        })
    }

    /// Version B: Runtime checks for unresolved dependences
    fn generate_version_b(analysis: &DependenceAnalysis) -> Option<Version> {
        let needs_runtime = analysis.edges.iter().any(|e| {
            matches!(
                e.dep_type,
                DependenceType::RuntimeCheckable { .. }
            )
        }) || analysis.non_affine_deps.iter().any(|d| {
            matches!(d.dep_type, DependenceType::RuntimeCheckable { .. })
        });

        if !needs_runtime {
            return None;
        }

        let guards = Self::generate_runtime_guards(analysis);
        let transformations = Self::compute_transformations_with_guards(analysis, &guards);

        Some(Version {
            id: "B".into(),
            assumptions_checked: vec!["static_proven".into()],
            guards,
            dispatch_cost: 100, // ~100 cycles for version check
            code: String::new(),
            transformation_sequence: transformations,
            loop_kind: analysis.loop_kind.clone(),
        })
    }

    /// Version C: Speculative execution
    fn generate_version_c(analysis: &DependenceAnalysis) -> Option<Version> {
        let has_may_depend = analysis.edges.iter().any(|e| {
            matches!(e.dep_type, DependenceType::MayDepend | DependenceType::Unknown)
        }) || analysis.non_affine_deps.iter().any(|d| {
            matches!(d.dep_type, DependenceType::MayDepend | DependenceType::Unknown)
        });

        if !has_may_depend {
            return None;
        }

        Some(Version {
            id: "C".into(),
            assumptions_checked: vec!["speculative".into()],
            guards: vec!["speculation_guard".into()],
            dispatch_cost: 1000, // ~1000 cycles for chunk speculation
            code: String::new(),
            transformation_sequence: vec![], // Speculative - minimal transformations
            loop_kind: LoopKind::Unknown,
        })
    }

    /// Version D: Serial fallback
    fn generate_version_d(analysis: &DependenceAnalysis) -> Version {
        Version {
            id: "D".into(),
            assumptions_checked: vec![],
            guards: vec![],
            dispatch_cost: 0,
            code: String::new(), // Serial code
            transformation_sequence: vec![],
            loop_kind: LoopKind::Sequential,
        }
    }

    /// Compute transformations for fully static case
    fn compute_transformations_for_static(
        analysis: &DependenceAnalysis,
    ) -> Vec<Transformation> {
        let mut transformations = Vec::new();

        match analysis.loop_kind {
            LoopKind::Doall => {
                // Fully parallel - apply all beneficial transformations
                transformations.extend(Self::doall_transformations(analysis));
            }
            LoopKind::Dopar => {
                // Parallel with anti-dep resolution
                transformations.extend(Self::dopar_transformations(analysis));
            }
            LoopKind::Forall => {
                // Negative distances possible
                transformations.extend(Self::forall_transformations(analysis));
            }
            _ => {}
        }

        transformations
    }

    /// Transformations for Doall loops
    fn doall_transformations(analysis: &DependenceAnalysis) -> Vec<Transformation> {
        let mut t = Vec::new();

        // Can apply: interchange, tiling, strip-mining, fusion, fission
        t.push(Transformation {
            kind: TransformationKind::LoopInterchanging,
            params: TransformationParams::LoopInterchanging {
                loop1: 0,
                loop2: 1,
            },
            legality_proof: LegalityProof {
                is_legal: true,
                violated_dependences: vec![],
                condition: "No loop-carried dependences".into(),
                proof_obligations: vec!["Dependence graph empty".into()],
            },
        });

        // Add tiling
        t.push(Transformation {
            kind: TransformationKind::LoopTiling,
            params: TransformationParams::LoopTiling {
                tile_sizes: vec![32, 32],
                tile_offsets: vec![0, 0],
            },
            legality_proof: LegalityProof {
                is_legal: true,
                violated_dependences: vec![],
                condition: "All dependences loop-independent".into(),
                proof_obligations: vec!["Direction vector all Eq".into()],
            },
        });

        t
    }

    /// Transformations for Dopar loops
    fn dopar_transformations(analysis: &DependenceAnalysis) -> Vec<Transformation> {
        let mut t = Vec::new();

        // Need scalar expansion for anti-dependences
        t.push(Transformation {
            kind: TransformationKind::ScalarExpansion,
            params: TransformationParams::ScalarExpansion {
                scalar_name: "temp".into(),
                array_name: "temp_expanded".into(),
            },
            legality_proof: LegalityProof {
                is_legal: true,
                violated_dependences: vec![],
                condition: "No upward-exposed uses".into(),
                proof_obligations: vec!["Scalar def dominates all uses in same iteration".into()],
            },
        });

        t
    }

    /// Transformations for Forall loops
    fn forall_transformations(_analysis: &DependenceAnalysis) -> Vec<Transformation> {
        vec![Transformation {
            kind: TransformationKind::LoopReversal,
            params: TransformationParams::LoopReversal { step: 1 },
            legality_proof: LegalityProof {
                is_legal: true,
                violated_dependences: vec![],
                condition: "Forall semantics allow reversal".into(),
                proof_obligations: vec!["RHS computed before stores".into()],
            },
        }]
    }

    /// Transformations with runtime guards
    fn compute_transformations_with_guards(
        analysis: &DependenceAnalysis,
        guards: &[String],
    ) -> Vec<Transformation> {
        let mut t = Self::compute_transformations_for_static(analysis);
        // Add guarded versions
        for guard in guards {
            t.push(Transformation {
                kind: TransformationKind::Unswitching,
                params: TransformationParams::Unswitching {
                    test_expr: guard.clone(),
                    loop_level: 0,
                },
                legality_proof: LegalityProof {
                    is_legal: true,
                    violated_dependences: vec![],
                    condition: format!("Guard {} is loop-invariant", guard),
                    proof_obligations: vec!["Test independent of loop IVs".into()],
                },
            });
        }
        t
    }

    /// Generate runtime guards for dependences
    fn generate_runtime_guards(analysis: &DependenceAnalysis) -> Vec<String> {
        let mut guards = Vec::new();

        for edge in &analysis.edges {
            if let DependenceType::RuntimeCheckable { test } = &edge.dep_type {
                guards.push(format!("{:?}", test));
            }
        }

        for dep in &analysis.non_affine_deps {
            if let DependenceType::RuntimeCheckable { test } = &dep.dep_type {
                guards.push(format!("{:?}", test));
            }
        }

        guards
    }
}

/// Pareto selector for versions
pub struct ParetoSelector;

impl ParetoSelector {
    /// Select Pareto-optimal versions
    pub fn select(versions: &[Version]) -> Vec<Version> {
        let mut pareto = Vec::new();

        for v in versions {
            let mut dominated = false;
            let mut to_remove = Vec::new();

            for (i, p) in pareto.iter().enumerate() {
                if Self::dominates(p, v) {
                    dominated = true;
                    break;
                }
                if Self::dominates(v, p) {
                    to_remove.push(i);
                }
            }

            if !dominated {
                // Remove dominated versions
                for &i in to_remove.iter().rev() {
                    pareto.remove(i);
                }
                pareto.push(v.clone());
            }
        }

        pareto
    }

    /// Check if v1 dominates v2
    fn dominates(v1: &Version, v2: &Version) -> bool {
        let cost1 = v1.dispatch_cost as f64;
        let cost2 = v2.dispatch_cost as f64;

        // Coverage: number of assumptions checked
        let cov1 = v1.assumptions_checked.len() as f64;
        let cov2 = v2.assumptions_checked.len() as f64;

        (cost1 <= cost2 && cov1 >= cov2) && (cost1 < cost2 || cov1 > cov2)
    }
}

/// Cross-version deduplication
pub struct CrossVersionDedup;

impl CrossVersionDedup {
    /// Deduplicate hot inner loop bodies across versions
    pub fn dedup(versions: &mut [Version]) {
        if versions.len() <= 1 {
            return;
        }

        // Find common code prefix/suffix
        let common_body = Self::find_common_body(versions);

        if !common_body.is_empty() {
            for v in versions {
                // Extract guard/dispatch shell, keep shared body reference
                v.code = format!("SHARED_BODY({})", common_body);
            }
        }
    }

    fn find_common_body(versions: &[Version]) -> String {
        // Simplified: find longest common substring in code
        // Real implementation would use suffix arrays
        if versions.is_empty() {
            return String::new();
        }

        let first = &versions[0].code;
        let mut common = first.clone();

        for v in &versions[1..] {
            common = Self::longest_common_substring(&common, &v.code);
            if common.is_empty() {
                break;
            }
        }

        common
    }

    fn longest_common_substring(s1: &str, s2: &str) -> String {
        let bytes1 = s1.as_bytes();
        let bytes2 = s2.as_bytes();
        let mut max_len = 0;
        let mut end_pos = 0;

        for i in 0..bytes1.len() {
            for j in 0..bytes2.len() {
                let mut len = 0;
                while i + len < bytes1.len()
                    && j + len < bytes2.len()
                    && bytes1[i + len] == bytes2[j + len]
                {
                    len += 1;
                }
                if len > max_len {
                    max_len = len;
                    end_pos = i + len;
                }
            }
        }

        if max_len > 10 {
            // Minimum meaningful length
            s1[end_pos - max_len..end_pos].to_string()
        } else {
            String::new()
        }
    }
}

/// Runtime dispatcher
pub struct RuntimeDispatcher;

impl RuntimeDispatcher {
    /// Generate dispatcher code for version lattice
    pub fn generate_dispatcher(versions: &[Version]) -> String {
        if versions.is_empty() {
            return String::new();
        }

        let mut code = String::new();
        code.push_str("// SPP Runtime Dispatcher\n");

        // Sort by dispatch cost (cheapest first)
        let mut sorted = versions.to_vec();
        sorted.sort_by_key(|v| v.dispatch_cost);

        // Generate if-else chain
        for (i, v) in sorted.iter().enumerate() {
            if i == 0 {
                code.push_str(&format!("if ({}) {{\n", Self::guard_condition(v)));
            } else {
                code.push_str(&format!("else if ({}) {{\n", Self::guard_condition(v)));
            }
            code.push_str(&format!("    // Version {}\n", v.id));
            code.push_str(&format!("    {}\n", v.code));
            code.push_str("}\n");
        }

        // Final fallback
        if let Some(last) = versions.last() {
            if last.id == "D" {
                code.push_str("else {\n");
                code.push_str("    // Serial fallback\n");
                code.push_str("    SERIAL_VERSION();\n");
                code.push_str("}\n");
            }
        }

        code
    }

    fn guard_condition(version: &Version) -> String {
        if version.guards.is_empty() {
            "true".into()
        } else {
            version.guards.join(" && ")
        }
    }
}

/// Loop transformation legality checker
pub struct TransformationChecker;

impl TransformationChecker {
    /// Check legality of a transformation given dependence analysis
    pub fn check(
        kind: &TransformationKind,
        params: &TransformationParams,
        analysis: &DependenceAnalysis,
    ) -> LegalityProof {
        match kind {
            TransformationKind::StatementReordering => Self::check_reordering(params, analysis),
            TransformationKind::Unswitching => Self::check_unswitching(params, analysis),
            TransformationKind::LoopPeeling => Self::check_peeling(params, analysis),
            TransformationKind::IndexSetSplitting => Self::check_index_split(params, analysis),
            TransformationKind::ScalarExpansion => Self::check_scalar_expansion(params, analysis),
            TransformationKind::LoopFusion => Self::check_fusion(params, analysis),
            TransformationKind::LoopAlignment => Self::check_alignment(params, analysis),
            TransformationKind::LoopFission => Self::check_fission(params, analysis),
            TransformationKind::LoopReversal => Self::check_reversal(params, analysis),
            TransformationKind::LoopInterchanging => Self::check_interchange(params, analysis),
            TransformationKind::LoopSkewing => Self::check_skewing(params, analysis),
            TransformationKind::LinearLoopTransform => Self::check_linear_transform(params, analysis),
            TransformationKind::StripMining => Self::check_strip_mining(params, analysis),
            TransformationKind::LoopTiling => Self::check_tiling(params, analysis),
            TransformationKind::CircularLoopSkewing => Self::check_circular_skewing(params, analysis),
            TransformationKind::Striping => Self::check_striping(params, analysis),
            TransformationKind::LoopCollapsing => Self::check_collapsing(params, analysis),
            TransformationKind::LoopCoalescing => Self::check_coalescing(params, analysis),
            TransformationKind::ProcedureInlining => Self::check_inlining(params, analysis),
            TransformationKind::LoopEmbedding => Self::check_embedding(params, analysis),
            TransformationKind::LoopExtraction => Self::check_extraction(params, analysis),
        }
    }

    fn check_reordering(_params: &TransformationParams, analysis: &DependenceAnalysis) -> LegalityProof {
        // Legal if topological sort of dependence graph
        let violated: Vec<_> = analysis
            .edges
            .iter()
            .filter(|e| matches!(e.dep_type, DependenceType::Exact(_) | DependenceType::Bounded(_)))
            .cloned()
            .collect();

        LegalityProof {
            is_legal: violated.is_empty(),
            violated_dependences: violated,
            condition: "Topological sort of dependence graph".into(),
            proof_obligations: vec!["All dependences satisfied by order".into()],
        }
    }

    fn check_unswitching(params: &TransformationParams, _analysis: &DependenceAnalysis) -> LegalityProof {
        if let TransformationParams::Unswitching { test_expr, loop_level } = params {
            LegalityProof {
                is_legal: true, // Conservative: assume test is loop-invariant
                violated_dependences: vec![],
                condition: format!("Test '{}' is loop-invariant at level {}", test_expr, loop_level),
                proof_obligations: vec!["Test independent of loop IVs".into()],
            }
        } else {
            LegalityProof {
                is_legal: false,
                violated_dependences: vec![],
                condition: "Invalid params".into(),
                proof_obligations: vec![],
            }
        }
    }

    fn check_peeling(params: &TransformationParams, _analysis: &DependenceAnalysis) -> LegalityProof {
        if let TransformationParams::LoopPeeling { iterations, peel_first: _ } = params {
            LegalityProof {
                is_legal: true,
                violated_dependences: vec![],
                condition: format!("Peel {} iteration(s)", iterations),
                proof_obligations: vec!["Zero-trip guard if needed".into()],
            }
        } else {
            LegalityProof { is_legal: false, violated_dependences: vec![], condition: "Invalid".into(), proof_obligations: vec![] }
        }
    }

    fn check_index_split(params: &TransformationParams, _analysis: &DependenceAnalysis) -> LegalityProof {
        if let TransformationParams::IndexSetSplitting { split_point } = params {
            LegalityProof {
                is_legal: true,
                violated_dependences: vec![],
                condition: format!("Split at {}", split_point),
                proof_obligations: vec!["Partition covers full range".into(), "Parts are disjoint".into()],
            }
        } else {
            LegalityProof { is_legal: false, violated_dependences: vec![], condition: "Invalid".into(), proof_obligations: vec![] }
        }
    }

    fn check_scalar_expansion(params: &TransformationParams, _analysis: &DependenceAnalysis) -> LegalityProof {
        if let TransformationParams::ScalarExpansion { scalar_name, array_name } = params {
            LegalityProof {
                is_legal: true,
                violated_dependences: vec![],
                condition: format!("Expand scalar {} to array {}", scalar_name, array_name),
                proof_obligations: vec!["No upward-exposed uses".into(), "Def dominates all uses in same iteration".into()],
            }
        } else {
            LegalityProof { is_legal: false, violated_dependences: vec![], condition: "Invalid".into(), proof_obligations: vec![] }
        }
    }

    fn check_fusion(params: &TransformationParams, analysis: &DependenceAnalysis) -> LegalityProof {
        if let TransformationParams::LoopFusion { first_loop, second_loop, alignment } = params {
            // Check cross-loop dependences
            let violated: Vec<_> = analysis
                .edges
                .iter()
                .filter(|e| {
                    // Cross-loop dependence from second to first would be violated
                    matches!(&e.dep_type, DependenceType::Exact(d) if d.iter().any(|&x| x < 0))
                })
                .cloned()
                .collect();

            LegalityProof {
                is_legal: violated.is_empty(),
                violated_dependences: violated,
                condition: format!("Fuse {} with {} at alignment {}", first_loop, second_loop, alignment),
                proof_obligations: vec!["All cross-loop dependences flow forward".into()],
            }
        } else {
            LegalityProof { is_legal: false, violated_dependences: vec![], condition: "Invalid".into(), proof_obligations: vec![] }
        }
    }

    fn check_alignment(params: &TransformationParams, _analysis: &DependenceAnalysis) -> LegalityProof {
        if let TransformationParams::LoopAlignment { m } = params {
            LegalityProof {
                is_legal: true,
                violated_dependences: vec![],
                condition: format!("Alignment m = {}", m),
                proof_obligations: vec!["m eliminates negative distances".into()],
            }
        } else {
            LegalityProof { is_legal: false, violated_dependences: vec![], condition: "Invalid".into(), proof_obligations: vec![] }
        }
    }

    fn check_fission(params: &TransformationParams, analysis: &DependenceAnalysis) -> LegalityProof {
        if let TransformationParams::LoopFission { scc_partition } = params {
            // Build statement-level dependence graph and find SCCs
            let violated: Vec<_> = analysis
                .edges
                .iter()
                .filter(|e| {
                    // Check if dependence crosses SCC boundary in wrong direction
                    let src_scc = Self::find_scc(e.src, scc_partition);
                    let dst_scc = Self::find_scc(e.dst, scc_partition);
                    src_scc != dst_scc && src_scc > dst_scc
                })
                .cloned()
                .collect();

            LegalityProof {
                is_legal: violated.is_empty(),
                violated_dependences: violated,
                condition: "SCCs form valid partition".into(),
                proof_obligations: vec!["Topological order of condensation graph".into()],
            }
        } else {
            LegalityProof { is_legal: false, violated_dependences: vec![], condition: "Invalid".into(), proof_obligations: vec![] }
        }
    }

    fn find_scc(node: usize, partition: &[Vec<usize>]) -> usize {
        for (i, scc) in partition.iter().enumerate() {
            if scc.contains(&node) {
                return i;
            }
        }
        0
    }

    fn check_reversal(params: &TransformationParams, analysis: &DependenceAnalysis) -> LegalityProof {
        if let TransformationParams::LoopReversal { step } = params {
            let violated: Vec<_> = analysis
                .edges
                .iter()
                .filter(|e| matches!(e.dep_type, DependenceType::Exact(_) | DependenceType::Bounded(_)))
                .cloned()
                .collect();

            LegalityProof {
                is_legal: violated.is_empty() || *step == 1,
                violated_dependences: violated,
                condition: format!("Reversal with step {}", step),
                proof_obligations: vec!["No loop-carried dependences for sequential loops".into()],
            }
        } else {
            LegalityProof { is_legal: false, violated_dependences: vec![], condition: "Invalid".into(), proof_obligations: vec![] }
        }
    }

    fn check_interchange(params: &TransformationParams, analysis: &DependenceAnalysis) -> LegalityProof {
        if let TransformationParams::LoopInterchanging { loop1, loop2 } = params {
            // Check for (<,>) direction vectors
            let violated: Vec<_> = analysis
                .edges
                .iter()
                .filter(|e| {
                    if e.direction.len() > *loop1.max(loop2) {
                        matches!(
                            (e.direction[*loop1], e.direction[*loop2]),
                            (Direction::Lt, Direction::Gt)
                        )
                    } else {
                        false
                    }
                })
                .cloned()
                .collect();

            LegalityProof {
                is_legal: violated.is_empty(),
                violated_dependences: violated,
                condition: format!("Interchange loops {} and {}", loop1, loop2),
                proof_obligations: vec!["No dependence has direction (<,>)".into()],
            }
        } else {
            LegalityProof { is_legal: false, violated_dependences: vec![], condition: "Invalid".into(), proof_obligations: vec![] }
        }
    }

    fn check_skewing(params: &TransformationParams, _analysis: &DependenceAnalysis) -> LegalityProof {
        if let TransformationParams::LoopSkewing { factor, outer_loop, inner_loop } = params {
            LegalityProof {
                is_legal: true, // Unimodular always legal
                violated_dependences: vec![],
                condition: format!("Skew factor {} on loops {}->{}", factor, outer_loop, inner_loop),
                proof_obligations: vec!["Resulting distances allow desired transform".into()],
            }
        } else {
            LegalityProof { is_legal: false, violated_dependences: vec![], condition: "Invalid".into(), proof_obligations: vec![] }
        }
    }

    fn check_linear_transform(params: &TransformationParams, _analysis: &DependenceAnalysis) -> LegalityProof {
        if let TransformationParams::LinearLoopTransform { matrix } = params {
            // Check unimodularity
            let det = Self::determinant(matrix);
            LegalityProof {
                is_legal: det == 1 || det == -1,
                violated_dependences: vec![],
                condition: format!("Transform matrix det = {}", det),
                proof_obligations: vec!["0 ⪯ T·d for all d".into()],
            }
        } else {
            LegalityProof { is_legal: false, violated_dependences: vec![], condition: "Invalid".into(), proof_obligations: vec![] }
        }
    }

    fn determinant(matrix: &[Vec<i64>]) -> i64 {
        match matrix.len() {
            1 => matrix[0][0],
            2 => matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0],
            _ => {
                // Simplified: assume 2x2 for now
                matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]
            }
        }
    }

    fn check_strip_mining(params: &TransformationParams, _analysis: &DependenceAnalysis) -> LegalityProof {
        if let TransformationParams::StripMining { strip_size } = params {
            LegalityProof {
                is_legal: *strip_size > 0,
                violated_dependences: vec![],
                condition: format!("Strip size {}", strip_size),
                proof_obligations: vec!["Dependence distances modified per formula".into()],
            }
        } else {
            LegalityProof { is_legal: false, violated_dependences: vec![], condition: "Invalid".into(), proof_obligations: vec![] }
        }
    }

    fn check_tiling(params: &TransformationParams, analysis: &DependenceAnalysis) -> LegalityProof {
        if let TransformationParams::LoopTiling { tile_sizes, tile_offsets } = params {
            // Check same as strip-mining for tile loop + interchange legality
            let violated: Vec<_> = analysis
                .edges
                .iter()
                .filter(|e| matches!(e.dep_type, DependenceType::Exact(_) | DependenceType::Bounded(_)))
                .cloned()
                .collect();

            LegalityProof {
                is_legal: violated.is_empty(),
                violated_dependences: violated,
                condition: format!("Tile sizes {:?}, offsets {:?}", tile_sizes, tile_offsets),
                proof_obligations: vec!["Interchange of tile/element loops legal".into()],
            }
        } else {
            LegalityProof { is_legal: false, violated_dependences: vec![], condition: "Invalid".into(), proof_obligations: vec![] }
        }
    }

    fn check_circular_skewing(params: &TransformationParams, analysis: &DependenceAnalysis) -> LegalityProof {
        if let TransformationParams::CircularLoopSkewing { modulus } = params {
            // Inner loop must carry no dependences
            let violated: Vec<_> = analysis
                .edges
                .iter()
                .filter(|e| e.level == 1 && matches!(e.dep_type, DependenceType::Exact(_) | DependenceType::Bounded(_)))
                .cloned()
                .collect();

            LegalityProof {
                is_legal: violated.is_empty(),
                violated_dependences: violated,
                condition: format!("Circular skew modulus {}", modulus),
                proof_obligations: vec!["Inner loop has no loop-carried dependences".into()],
            }
        } else {
            LegalityProof { is_legal: false, violated_dependences: vec![], condition: "Invalid".into(), proof_obligations: vec![] }
        }
    }

    fn check_striping(params: &TransformationParams, analysis: &DependenceAnalysis) -> LegalityProof {
        if let TransformationParams::Striping { strip_size } = params {
            // Strip-mining + interchange - check for negative distances
            let violated: Vec<_> = analysis
                .edges
                .iter()
                .filter(|e| {
                    if e.direction.len() >= 2 {
                        matches!(e.direction[0], Direction::Gt) // Would become negative after interchange
                    } else {
                        false
                    }
                })
                .cloned()
                .collect();

            LegalityProof {
                is_legal: violated.is_empty(),
                violated_dependences: violated,
                condition: format!("Striping with size {}", strip_size),
                proof_obligations: vec!["No negative distance vectors after interchange".into()],
            }
        } else {
            LegalityProof { is_legal: false, violated_dependences: vec![], condition: "Invalid".into(), proof_obligations: vec![] }
        }
    }

    fn check_collapsing(params: &TransformationParams, _analysis: &DependenceAnalysis) -> LegalityProof {
        if let TransformationParams::LoopCollapsing { outer_loop, inner_loop } = params {
            LegalityProof {
                is_legal: true,
                violated_dependences: vec![],
                condition: format!("Collapse loops {} and {}", outer_loop, inner_loop),
                proof_obligations: vec!["Array bounds match loop limits, strides constant".into()],
            }
        } else {
            LegalityProof { is_legal: false, violated_dependences: vec![], condition: "Invalid".into(), proof_obligations: vec![] }
        }
    }

    fn check_coalescing(params: &TransformationParams, _analysis: &DependenceAnalysis) -> LegalityProof {
        if let TransformationParams::LoopCoalescing { outer_loop, inner_loop } = params {
            LegalityProof {
                is_legal: true,
                violated_dependences: vec![],
                condition: format!("Coalesce loops {} and {}", outer_loop, inner_loop),
                proof_obligations: vec!["Loop limits invariant".into()],
            }
        } else {
            LegalityProof { is_legal: false, violated_dependences: vec![], condition: "Invalid".into(), proof_obligations: vec![] }
        }
    }

    fn check_inlining(params: &TransformationParams, _analysis: &DependenceAnalysis) -> LegalityProof {
        if let TransformationParams::ProcedureInlining { callee } = params {
            LegalityProof {
                is_legal: true,
                violated_dependences: vec![],
                condition: format!("Inline {}", callee),
                proof_obligations: vec!["Always legal".into()],
            }
        } else {
            LegalityProof { is_legal: false, violated_dependences: vec![], condition: "Invalid".into(), proof_obligations: vec![] }
        }
    }

    fn check_embedding(params: &TransformationParams, _analysis: &DependenceAnalysis) -> LegalityProof {
        if let TransformationParams::LoopEmbedding { caller_loop, callee } = params {
            LegalityProof {
                is_legal: true,
                violated_dependences: vec![],
                condition: format!("Embed {} into {}", caller_loop, callee),
                proof_obligations: vec![],
            }
        } else {
            LegalityProof { is_legal: false, violated_dependences: vec![], condition: "Invalid".into(), proof_obligations: vec![] }
        }
    }

    fn check_extraction(params: &TransformationParams, _analysis: &DependenceAnalysis) -> LegalityProof {
        if let TransformationParams::LoopExtraction { loop_name, callee } = params {
            LegalityProof {
                is_legal: true,
                violated_dependences: vec![],
                condition: format!("Extract {} from {}", loop_name, callee),
                proof_obligations: vec![],
            }
        } else {
            LegalityProof { is_legal: false, violated_dependences: vec![], condition: "Invalid".into(), proof_obligations: vec![] }
        }
    }
}

/// Main entry point for Layer 2
pub fn spp_layer2_generate_versions(analysis: &DependenceAnalysis) -> Vec<Version> {
    let versions = VersionLatticeGenerator::generate(analysis);
    let pareto = ParetoSelector::select(&versions);
    pareto
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layer1::types::{DependenceEdge, DependenceType, Direction, LoopKind, EffectSummary, AliasInfo, ReductionInfo, RecurrenceInfo, CrossLoopDependence, NonAffineDependence};

    fn sample_analysis() -> DependenceAnalysis {
        DependenceAnalysis {
            loop_hash: "test".into(),
            edges: vec![],
            loop_kind: LoopKind::Doall,
            reductions: vec![],
            recurrences: vec![],
            alias_info: AliasInfo { may_alias: vec![], must_alias: vec![], no_alias: vec![], disjoint_arrays: vec![] },
            effect_summary: EffectSummary { reads: vec![], writes: vec![], allocates: vec![], throws: false, blocks: false, atomic: false, io: false, unknown: false },
            cross_loop_deps: vec![],
            non_affine_deps: vec![],
        }
    }

    #[test]
    fn test_version_lattice() {
        let analysis = sample_analysis();
        let versions = VersionLatticeGenerator::generate(&analysis);
        assert!(!versions.is_empty());
        assert!(versions.iter().any(|v| v.id == "A"));
        assert!(versions.iter().any(|v| v.id == "D"));
    }

    #[test]
    fn test_pareto_selector() {
        let versions = vec![
            Version { id: "A".into(), assumptions_checked: vec!["a".into()], guards: vec![], dispatch_cost: 10, code: "".into(), transformation_sequence: vec![], loop_kind: LoopKind::Doall },
            Version { id: "B".into(), assumptions_checked: vec!["a".into(), "b".into()], guards: vec!["b".into()], dispatch_cost: 100, code: "".into(), transformation_sequence: vec![], loop_kind: LoopKind::Doall },
        ];
        let pareto = ParetoSelector::select(&versions);
        assert_eq!(pareto.len(), 2); // Neither dominates (B has more coverage but higher cost)
    }

    #[test]
    fn test_transformation_checker() {
        let analysis = sample_analysis();
        let proof = TransformationChecker::check(
            &TransformationKind::LoopInterchanging,
            &TransformationParams::LoopInterchanging { loop1: 0, loop2: 1 },
            &analysis,
        );
        assert!(proof.is_legal);
    }

    // -----------------------------------------------------------------------
    // Transformation legality: a positive and a negative case for every one of
    // the 21 `TransformationKind`s.
    //
    // The checker is *mixed* by design (AGENTS.md §4.3): eight kinds are
    // dependence-driven, two validate their parameters, and eleven are
    // heuristic always-legal with their proof obligations recorded as strings.
    // The tests below keep those three groups apart rather than pretending all
    // 21 have a dependence-driven negative case — see
    // `always_legal_kinds_reject_only_on_a_wrong_params_variant` for the honest
    // statement of what the heuristic group can and cannot refuse.
    // -----------------------------------------------------------------------

    /// An analysis carrying exactly `edges`; everything else empty.
    fn analysis_with(edges: Vec<DependenceEdge>) -> DependenceAnalysis {
        DependenceAnalysis {
            loop_hash: "legality".into(),
            edges,
            loop_kind: LoopKind::Sequential,
            reductions: vec![],
            recurrences: vec![],
            alias_info: AliasInfo { may_alias: vec![], must_alias: vec![], no_alias: vec![], disjoint_arrays: vec![] },
            effect_summary: EffectSummary { reads: vec![], writes: vec![], allocates: vec![], throws: false, blocks: false, atomic: false, io: false, unknown: false },
            cross_loop_deps: vec![],
            non_affine_deps: vec![],
        }
    }

    fn dep(dep_type: DependenceType, level: usize, distance: Vec<i64>, direction: Vec<Direction>) -> DependenceEdge {
        DependenceEdge { src: 0, dst: 1, dep_type, level, distance, direction }
    }

    fn exact(level: usize, distance: Vec<i64>) -> DependenceEdge {
        let direction = distance.iter().map(|&d| Direction::of_delta(d)).collect();
        dep(DependenceType::Exact(distance.clone()), level, distance, direction)
    }

    fn check(
        kind: &TransformationKind,
        params: TransformationParams,
        analysis: &DependenceAnalysis,
    ) -> LegalityProof {
        TransformationChecker::check(kind, &params, analysis)
    }

    /// The eight dependence-driven kinds. Each gets a dependence analysis under
    /// which the transformation is legal and one under which it is refused, and
    /// the refusal must name the dependence that caused it.
    #[test]
    fn dependence_driven_kinds_have_real_negative_cases() {
        // ---- StatementReordering: legal with no ordering constraint, illegal
        // with any carried dependence. ----
        let legal = check(
            &TransformationKind::StatementReordering,
            TransformationParams::StatementReordering { order: vec![1, 0] },
            &analysis_with(vec![]),
        );
        assert!(legal.is_legal, "reordering an edge-free body is legal");
        let illegal = check(
            &TransformationKind::StatementReordering,
            TransformationParams::StatementReordering { order: vec![1, 0] },
            &analysis_with(vec![exact(0, vec![1])]),
        );
        assert!(!illegal.is_legal, "a carried dependence forbids reordering");
        assert_eq!(illegal.violated_dependences.len(), 1, "the refusal must name the edge");

        // ---- LoopFusion: legal when every cross-loop distance is forward,
        // illegal as soon as one runs backwards. ----
        let legal = check(
            &TransformationKind::LoopFusion,
            TransformationParams::LoopFusion { first_loop: "L1".into(), second_loop: "L2".into(), alignment: 0 },
            &analysis_with(vec![exact(0, vec![1])]),
        );
        assert!(legal.is_legal, "a forward-only distance set fuses");
        let illegal = check(
            &TransformationKind::LoopFusion,
            TransformationParams::LoopFusion { first_loop: "L1".into(), second_loop: "L2".into(), alignment: 0 },
            &analysis_with(vec![exact(0, vec![-1])]),
        );
        assert!(!illegal.is_legal, "a backward cross-loop distance forbids fusion");
        assert_eq!(illegal.violated_dependences.len(), 1);

        // ---- LoopFission: legal when the partition is a topological order of
        // the condensation, illegal when an edge crosses it backwards. ----
        let partition = vec![vec![0usize], vec![1usize]];
        let legal = check(
            &TransformationKind::LoopFission,
            TransformationParams::LoopFission { scc_partition: partition.clone() },
            &analysis_with(vec![DependenceEdge { src: 0, dst: 1, ..exact(0, vec![1]) }]),
        );
        assert!(legal.is_legal, "SCC 0 -> SCC 1 is a valid fission order");
        let illegal = check(
            &TransformationKind::LoopFission,
            TransformationParams::LoopFission { scc_partition: partition },
            &analysis_with(vec![DependenceEdge { src: 1, dst: 0, ..exact(0, vec![1]) }]),
        );
        assert!(!illegal.is_legal, "SCC 1 -> SCC 0 crosses the partition backwards");
        assert_eq!(illegal.violated_dependences.len(), 1);

        // ---- LoopReversal: legal with no carried dependence at any step, and
        // legal with step 1 even when one exists; illegal otherwise. ----
        let legal = check(
            &TransformationKind::LoopReversal,
            TransformationParams::LoopReversal { step: 2 },
            &analysis_with(vec![]),
        );
        assert!(legal.is_legal, "reversing an independent loop is legal");
        let step1_escape = check(
            &TransformationKind::LoopReversal,
            TransformationParams::LoopReversal { step: 1 },
            &analysis_with(vec![exact(0, vec![1])]),
        );
        assert!(step1_escape.is_legal, "step 1 is the documented escape hatch");
        let illegal = check(
            &TransformationKind::LoopReversal,
            TransformationParams::LoopReversal { step: 2 },
            &analysis_with(vec![exact(0, vec![1])]),
        );
        assert!(!illegal.is_legal, "a carried dependence forbids a non-unit reversal");
        assert_eq!(illegal.violated_dependences.len(), 1);

        // ---- LoopInterchanging: legal unless a direction vector is (<,>). ----
        let legal = check(
            &TransformationKind::LoopInterchanging,
            TransformationParams::LoopInterchanging { loop1: 0, loop2: 1 },
            &analysis_with(vec![exact(0, vec![1, 0])]),
        );
        assert!(legal.is_legal, "no (<,>) direction vector: interchange is legal");
        let illegal = check(
            &TransformationKind::LoopInterchanging,
            TransformationParams::LoopInterchanging { loop1: 0, loop2: 1 },
            &analysis_with(vec![dep(
                DependenceType::Exact(vec![0, 0]),
                0,
                vec![0, 0],
                vec![Direction::Lt, Direction::Gt],
            )]),
        );
        assert!(!illegal.is_legal, "a (<,>) direction vector forbids interchange");
        assert_eq!(illegal.violated_dependences.len(), 1);

        // ---- LoopTiling: legal with no carried dependence, illegal with one. ----
        let legal = check(
            &TransformationKind::LoopTiling,
            TransformationParams::LoopTiling { tile_sizes: vec![32, 32], tile_offsets: vec![0, 0] },
            &analysis_with(vec![]),
        );
        assert!(legal.is_legal, "tiling an independent nest is legal");
        let illegal = check(
            &TransformationKind::LoopTiling,
            TransformationParams::LoopTiling { tile_sizes: vec![32, 32], tile_offsets: vec![0, 0] },
            &analysis_with(vec![exact(0, vec![1, 0])]),
        );
        assert!(!illegal.is_legal, "a carried dependence forbids tiling");
        assert_eq!(illegal.violated_dependences.len(), 1);

        // ---- CircularLoopSkewing: legal when the inner level is clean, illegal
        // when the inner level carries a dependence. ----
        let legal = check(
            &TransformationKind::CircularLoopSkewing,
            TransformationParams::CircularLoopSkewing { modulus: 4 },
            &analysis_with(vec![exact(0, vec![1, 0])]),
        );
        assert!(legal.is_legal, "a level-0 dependence leaves the inner loop free");
        let illegal = check(
            &TransformationKind::CircularLoopSkewing,
            TransformationParams::CircularLoopSkewing { modulus: 4 },
            &analysis_with(vec![exact(1, vec![0, 1])]),
        );
        assert!(!illegal.is_legal, "a level-1 dependence forbids circular skewing");
        assert_eq!(illegal.violated_dependences.len(), 1);

        // ---- Striping: legal unless the outermost direction is `>`, because a
        // positive outer distance would become negative after the interchange
        // striping performs. ----
        let legal = check(
            &TransformationKind::Striping,
            TransformationParams::Striping { strip_size: 8 },
            &analysis_with(vec![exact(0, vec![0, 1])]),
        );
        assert!(legal.is_legal, "an equal outermost direction stripes");
        let illegal = check(
            &TransformationKind::Striping,
            TransformationParams::Striping { strip_size: 8 },
            &analysis_with(vec![exact(0, vec![1, 0])]),
        );
        assert!(!illegal.is_legal, "a `>` outermost direction forbids striping");
        assert_eq!(illegal.violated_dependences.len(), 1);
    }

    /// The two kinds that validate their own parameters rather than reading the
    /// dependence set. Both have a genuine, non-heuristic negative case.
    #[test]
    fn parameter_validated_kinds_have_real_negative_cases() {
        // ---- LinearLoopTransform: unimodularity. ----
        let identity = vec![vec![1i64, 0], vec![0, 1]];
        let legal = check(
            &TransformationKind::LinearLoopTransform,
            TransformationParams::LinearLoopTransform { matrix: identity.clone() },
            &analysis_with(vec![]),
        );
        assert!(legal.is_legal, "det = 1 is unimodular");
        let swap = vec![vec![0i64, 1], vec![1, 0]];
        let legal_det_minus_one = check(
            &TransformationKind::LinearLoopTransform,
            TransformationParams::LinearLoopTransform { matrix: swap },
            &analysis_with(vec![]),
        );
        assert!(legal_det_minus_one.is_legal, "det = -1 is unimodular too");
        let singular = vec![vec![2i64, 0], vec![0, 1]];
        let illegal = check(
            &TransformationKind::LinearLoopTransform,
            TransformationParams::LinearLoopTransform { matrix: singular },
            &analysis_with(vec![]),
        );
        assert!(!illegal.is_legal, "det = 2 is not unimodular: the transform is illegal");
        assert!(illegal.condition.contains("det = 2"), "condition was {:?}", illegal.condition);

        // ---- StripMining: a non-positive strip size is refused. ----
        let legal = check(
            &TransformationKind::StripMining,
            TransformationParams::StripMining { strip_size: 64 },
            &analysis_with(vec![]),
        );
        assert!(legal.is_legal, "a positive strip size is accepted");
        let illegal = check(
            &TransformationKind::StripMining,
            TransformationParams::StripMining { strip_size: 0 },
            &analysis_with(vec![]),
        );
        assert!(!illegal.is_legal, "a zero strip size is refused");
    }

    /// The eleven heuristic always-legal kinds. For each, the positive case is
    /// real: the checker returns `is_legal` with the documented proof
    /// obligations recorded as strings. The negative case is *only* the
    /// wrong-params-variant arm, which is a programming error rather than a
    /// dependence-driven refusal — see the next test.
    #[test]
    fn always_legal_heuristic_kinds_accept_their_own_parameters() {
        // A dependence-heavy analysis: if any of these kinds were secretly
        // reading the edge set, this is where it would show.
        let carried = analysis_with(vec![
            exact(0, vec![1]),
            exact(1, vec![0, 1]),
            dep(DependenceType::Bounded(vec![2, 2]), 0, vec![2, 2], vec![Direction::Lt, Direction::Lt]),
        ]);

        let cases: Vec<(&str, TransformationKind, TransformationParams, &str)> = vec![
            ("unswitching", TransformationKind::Unswitching,
             TransformationParams::Unswitching { test_expr: "i < n".into(), loop_level: 0 },
             "loop-invariant"),
            ("peeling", TransformationKind::LoopPeeling,
             TransformationParams::LoopPeeling { iterations: 2, peel_first: true },
             "Peel 2"),
            ("index-split", TransformationKind::IndexSetSplitting,
             TransformationParams::IndexSetSplitting { split_point: 16 },
             "Split at 16"),
            ("scalar-expansion", TransformationKind::ScalarExpansion,
             TransformationParams::ScalarExpansion { scalar_name: "t".into(), array_name: "t_arr".into() },
             "Expand scalar"),
            ("alignment", TransformationKind::LoopAlignment,
             TransformationParams::LoopAlignment { m: 3 },
             "Alignment m = 3"),
            ("skewing", TransformationKind::LoopSkewing,
             TransformationParams::LoopSkewing { factor: 2, outer_loop: 0, inner_loop: 1 },
             "Skew factor 2"),
            ("collapsing", TransformationKind::LoopCollapsing,
             TransformationParams::LoopCollapsing { outer_loop: 0, inner_loop: 1 },
             "Collapse loops 0 and 1"),
            ("coalescing", TransformationKind::LoopCoalescing,
             TransformationParams::LoopCoalescing { outer_loop: 0, inner_loop: 1 },
             "Coalesce loops 0 and 1"),
            ("inlining", TransformationKind::ProcedureInlining,
             TransformationParams::ProcedureInlining { callee: "f".into() },
             "Inline f"),
            ("embedding", TransformationKind::LoopEmbedding,
             TransformationParams::LoopEmbedding { caller_loop: "outer".into(), callee: "f".into() },
             "Embed outer into f"),
            ("extraction", TransformationKind::LoopExtraction,
             TransformationParams::LoopExtraction { loop_name: "inner".into(), callee: "f".into() },
             "Extract inner from f"),
        ];
        assert_eq!(cases.len(), 11, "the heuristic group has eleven kinds");

        for (name, kind, params, condition_fragment) in cases {
            let proof = check(&kind, params, &carried);
            assert!(
                proof.is_legal,
                "{}: the checker must accept its own parameters even under carried dependences",
                name
            );
            assert!(
                proof.condition.contains(condition_fragment),
                "{}: condition {:?} should mention {:?}",
                name,
                proof.condition,
                condition_fragment
            );
            // The proof obligations are recorded as strings, not discharged:
            // that is the documented state of this group.
            assert!(
                !proof.proof_obligations.is_empty() || name == "embedding" || name == "extraction",
                "{}: expected the documented proof obligations to be recorded",
                name
            );
        }
    }

    /// The honest statement of the heuristic group's limits: for all eleven
    /// always-legal kinds the *only* way to make the checker return
    /// `is_legal == false` is to hand it a `TransformationParams` variant that
    /// does not belong to the `TransformationKind` — a caller bug, not a
    /// dependence-driven refusal. No dependence analysis exists that these
    /// kinds refuse.
    #[test]
    fn always_legal_kinds_reject_only_on_a_wrong_params_variant() {
        // The heaviest analysis the checker can be handed: carried dependences
        // at every level, in both directions.
        let worst_case = analysis_with(vec![
            exact(0, vec![1]),
            exact(0, vec![-1]),
            exact(1, vec![0, 1]),
            exact(1, vec![0, -1]),
            dep(DependenceType::Bounded(vec![2, 2]), 0, vec![2, 2], vec![Direction::Lt, Direction::Lt]),
            dep(DependenceType::MustDepend, 0, vec![], vec![]),
        ]);

        // A params variant that belongs to none of the eleven heuristic kinds.
        let wrong = TransformationParams::StatementReordering { order: vec![0, 1] };

        let kinds = [
            TransformationKind::Unswitching,
            TransformationKind::LoopPeeling,
            TransformationKind::IndexSetSplitting,
            TransformationKind::ScalarExpansion,
            TransformationKind::LoopAlignment,
            TransformationKind::LoopSkewing,
            TransformationKind::LoopCollapsing,
            TransformationKind::LoopCoalescing,
            TransformationKind::ProcedureInlining,
            TransformationKind::LoopEmbedding,
            TransformationKind::LoopExtraction,
        ];

        for kind in &kinds {
            // With the right parameters the kind is always legal.
            let right = match kind {
                TransformationKind::Unswitching => TransformationParams::Unswitching { test_expr: "c".into(), loop_level: 0 },
                TransformationKind::LoopPeeling => TransformationParams::LoopPeeling { iterations: 1, peel_first: false },
                TransformationKind::IndexSetSplitting => TransformationParams::IndexSetSplitting { split_point: 0 },
                TransformationKind::ScalarExpansion => TransformationParams::ScalarExpansion { scalar_name: "s".into(), array_name: "a".into() },
                TransformationKind::LoopAlignment => TransformationParams::LoopAlignment { m: 0 },
                TransformationKind::LoopSkewing => TransformationParams::LoopSkewing { factor: 1, outer_loop: 0, inner_loop: 1 },
                TransformationKind::LoopCollapsing => TransformationParams::LoopCollapsing { outer_loop: 0, inner_loop: 1 },
                TransformationKind::LoopCoalescing => TransformationParams::LoopCoalescing { outer_loop: 0, inner_loop: 1 },
                TransformationKind::ProcedureInlining => TransformationParams::ProcedureInlining { callee: "g".into() },
                TransformationKind::LoopEmbedding => TransformationParams::LoopEmbedding { caller_loop: "L".into(), callee: "g".into() },
                TransformationKind::LoopExtraction => TransformationParams::LoopExtraction { loop_name: "L".into(), callee: "g".into() },
                _ => unreachable!("this test only names the eleven heuristic kinds"),
            };
            let ok = check(kind, right, &worst_case);
            assert!(ok.is_legal, "{:?}: must stay legal under any dependence set", kind);

            // With a foreign params variant it refuses — and that is the whole
            // of its refusal power.
            let bad = check(kind, wrong.clone(), &worst_case);
            assert!(
                !bad.is_legal,
                "{:?}: the only rejection path is a wrong params variant",
                kind
            );
            assert!(
                bad.violated_dependences.is_empty(),
                "{:?}: a wrong params variant is not a dependence violation",
                kind
            );
        }
    }

    /// Every one of the 21 kinds is reachable through `check` with its own
    /// parameters, and exactly the eight dependence-driven kinds change their
    /// verdict when the edge set changes. The eleven heuristic kinds and the two
    /// parameter-validated kinds are edge-independent by construction.
    #[test]
    fn all_twenty_one_kinds_are_reachable_and_only_the_dependence_driven_eight_move() {
        let empty = analysis_with(vec![]);
        // One edge set engineered to trip every one of the eight
        // dependence-driven predicates at once:
        //   e1 Exact([-1])            -> a negative distance: fusion, reordering, tiling, reversal
        //   e2 Exact([0,1]) @ level 1 -> inner-level carried: circular skewing; and src=1 -> dst=0: fission
        //   e3 direction (Lt, Gt)     -> interchange
        //   e4 direction (Gt, Eq)     -> striping
        let carried = analysis_with(vec![
            DependenceEdge { src: 0, dst: 1, ..exact(0, vec![-1]) },
            DependenceEdge { src: 1, dst: 0, ..exact(1, vec![0, 1]) },
            dep(DependenceType::Exact(vec![-1, 1]), 0, vec![-1, 1], vec![Direction::Lt, Direction::Gt]),
            dep(DependenceType::Exact(vec![1, 0]), 0, vec![1, 0], vec![Direction::Gt, Direction::Eq]),
        ]);

        let all: Vec<(TransformationKind, TransformationParams)> = vec![
            (TransformationKind::StatementReordering, TransformationParams::StatementReordering { order: vec![0, 1] }),
            (TransformationKind::Unswitching, TransformationParams::Unswitching { test_expr: "c".into(), loop_level: 0 }),
            (TransformationKind::LoopPeeling, TransformationParams::LoopPeeling { iterations: 1, peel_first: true }),
            (TransformationKind::IndexSetSplitting, TransformationParams::IndexSetSplitting { split_point: 8 }),
            (TransformationKind::ScalarExpansion, TransformationParams::ScalarExpansion { scalar_name: "s".into(), array_name: "a".into() }),
            (TransformationKind::LoopFusion, TransformationParams::LoopFusion { first_loop: "A".into(), second_loop: "B".into(), alignment: 0 }),
            (TransformationKind::LoopAlignment, TransformationParams::LoopAlignment { m: 1 }),
            (TransformationKind::LoopFission, TransformationParams::LoopFission { scc_partition: vec![vec![0], vec![1]] }),
            (TransformationKind::LoopReversal, TransformationParams::LoopReversal { step: 2 }),
            (TransformationKind::LoopInterchanging, TransformationParams::LoopInterchanging { loop1: 0, loop2: 1 }),
            (TransformationKind::LoopSkewing, TransformationParams::LoopSkewing { factor: 1, outer_loop: 0, inner_loop: 1 }),
            (TransformationKind::LinearLoopTransform, TransformationParams::LinearLoopTransform { matrix: vec![vec![1, 0], vec![0, 1]] }),
            (TransformationKind::StripMining, TransformationParams::StripMining { strip_size: 8 }),
            (TransformationKind::LoopTiling, TransformationParams::LoopTiling { tile_sizes: vec![16, 16], tile_offsets: vec![0, 0] }),
            (TransformationKind::CircularLoopSkewing, TransformationParams::CircularLoopSkewing { modulus: 2 }),
            (TransformationKind::Striping, TransformationParams::Striping { strip_size: 4 }),
            (TransformationKind::LoopCollapsing, TransformationParams::LoopCollapsing { outer_loop: 0, inner_loop: 1 }),
            (TransformationKind::LoopCoalescing, TransformationParams::LoopCoalescing { outer_loop: 0, inner_loop: 1 }),
            (TransformationKind::ProcedureInlining, TransformationParams::ProcedureInlining { callee: "g".into() }),
            (TransformationKind::LoopEmbedding, TransformationParams::LoopEmbedding { caller_loop: "L".into(), callee: "g".into() }),
            (TransformationKind::LoopExtraction, TransformationParams::LoopExtraction { loop_name: "L".into(), callee: "g".into() }),
        ];
        assert_eq!(all.len(), 21, "the catalog has 21 kinds");

        let mut moved: Vec<&str> = Vec::new();
        for (kind, params) in &all {
            let a = check(kind, params.clone(), &empty);
            let b = check(kind, params.clone(), &carried);
            assert!(a.is_legal, "{:?}: must be legal on an edge-free analysis", kind);
            if a.is_legal != b.is_legal {
                moved.push(match kind {
                    TransformationKind::StatementReordering => "reordering",
                    TransformationKind::LoopFusion => "fusion",
                    TransformationKind::LoopFission => "fission",
                    TransformationKind::LoopReversal => "reversal",
                    TransformationKind::LoopInterchanging => "interchange",
                    TransformationKind::LoopTiling => "tiling",
                    TransformationKind::CircularLoopSkewing => "circular-skewing",
                    TransformationKind::Striping => "striping",
                    _ => "unexpected",
                });
            }
        }
        assert_eq!(
            moved,
            vec!["reordering", "fusion", "fission", "reversal", "interchange", "tiling", "circular-skewing", "striping"],
            "exactly the eight dependence-driven kinds move with the edge set"
        );
    }

    #[test]
    fn test_cross_version_dedup() {
        let mut versions = vec![
            Version { id: "A".into(), assumptions_checked: vec![], guards: vec![], dispatch_cost: 0, code: "common_body_inner_loop".into(), transformation_sequence: vec![], loop_kind: LoopKind::Doall },
            Version { id: "B".into(), assumptions_checked: vec![], guards: vec![], dispatch_cost: 100, code: "common_body_inner_loop_guarded".into(), transformation_sequence: vec![], loop_kind: LoopKind::Doall },
        ];
        CrossVersionDedup::dedup(&mut versions);
        // Should find common prefix
    }

    #[test]
    fn test_runtime_dispatcher() {
        let versions = vec![
            Version { id: "A".into(), assumptions_checked: vec!["a".into()], guards: vec![], dispatch_cost: 0, code: "A_CODE".into(), transformation_sequence: vec![], loop_kind: LoopKind::Doall },
            Version { id: "D".into(), assumptions_checked: vec![], guards: vec![], dispatch_cost: 0, code: "D_CODE".into(), transformation_sequence: vec![], loop_kind: LoopKind::Sequential },
        ];
        let dispatcher = RuntimeDispatcher::generate_dispatcher(&versions);
        assert!(dispatcher.contains("Version A"));
        assert!(dispatcher.contains("Version D"));
    }
}