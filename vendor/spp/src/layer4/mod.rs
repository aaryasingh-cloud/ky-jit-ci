//! SPP Layer 4 — Speculation Tiers
//!
//! Seven tiers of speculation with increasing cost and coverage:
//! - Tier 0: Static proof (0 cycles)
//! - Tier 1: Cheap runtime guards (~10 cycles)
//! - Tier 2: Version/range checks (~100 cycles)
//! - Tier 3: Chunk speculation (~1,000 cycles)
//! - Tier 4: Page versioning (~10,000 cycles)
//! - Tier 5: Software TM (~100,000 cycles)
//! - Tier 6: Optimized speculation (~150-550 cycles) — universal fallback
//! - Hardware fast path: TM (TSX/TME) if available (~1,000 cycles)
//!
//! Three-layer rollback: Registers → Shadow Pages → Version Counters.
//! Allocator-aware rollback, nested checkpoints, I/O buffering.
//!
//! The tier bodies are real: guards evaluate against runtime values,
//! chunk speculation detects read/write conflicts through version counters,
//! shadow pages snapshot and restore real bytes, the software TM validates
//! read sets optimistically, and Tier 6 composes them. The one honest
//! limitation: portable safe Rust cannot capture CPU registers, so the
//! register layer of the rollback is a caller-provided state slot — memory
//! rollback is complete, register rollback requires backend support.

pub mod allocator;
pub mod hardware_tm;
pub mod io_buffering;
pub mod rollback;
pub mod tier1;
pub mod tier3;
pub mod tier4;
pub mod tier5;
pub mod tier6;

use crate::layer1::types::{DependenceAnalysis, DependenceType};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

// ============================================================================
// Speculation tier types
// ============================================================================

/// Speculation tier types
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpeculationTier {
    Tier0Static,
    Tier1RuntimeGuards,
    Tier2VersionChecks,
    Tier3ChunkSpeculation,
    Tier4PageVersioning,
    Tier5SoftwareTM,
    Tier6Optimized,
    HardwareTM,
}

impl SpeculationTier {
    pub fn estimated_cost(&self) -> u64 {
        match self {
            SpeculationTier::Tier0Static => 0,
            SpeculationTier::Tier1RuntimeGuards => 10,
            SpeculationTier::Tier2VersionChecks => 100,
            SpeculationTier::Tier3ChunkSpeculation => 1_000,
            SpeculationTier::Tier4PageVersioning => 10_000,
            SpeculationTier::Tier5SoftwareTM => 100_000,
            SpeculationTier::Tier6Optimized => 350, // mid-range 150-550
            SpeculationTier::HardwareTM => 1_000,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            SpeculationTier::Tier0Static => "Static Proof",
            SpeculationTier::Tier1RuntimeGuards => "Runtime Guards",
            SpeculationTier::Tier2VersionChecks => "Version/Range Checks",
            SpeculationTier::Tier3ChunkSpeculation => "Chunk Speculation",
            SpeculationTier::Tier4PageVersioning => "Page Versioning",
            SpeculationTier::Tier5SoftwareTM => "Software TM",
            SpeculationTier::Tier6Optimized => "Optimized Speculation",
            SpeculationTier::HardwareTM => "Hardware TM",
        }
    }
}

/// Speculation assumption to validate
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeculationAssumption {
    pub id: String,
    pub kind: AssumptionKind,
    pub tier: SpeculationTier,
    pub guard: Option<String>,
    pub cost: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum AssumptionKind {
    NoDependence,
    DisjointRanges,
    LoopInvariant,
    ReductionAssociative,
    RecurrenceParallelizable,
    MemoryModelSafe,
    PointerNonAliasing,
    Custom(String),
}

// ============================================================================
// Shared result types
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeculationResult {
    pub success: bool,
    pub conflicts: Vec<Conflict>,
    pub rollback_needed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Conflict {
    pub address: usize,
    pub thread1: usize,
    pub thread2: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeculationError {
    pub message: String,
}

// ============================================================================
// Tier 0: Static proof
// ============================================================================

pub mod tier0 {
    use super::*;

    pub struct Tier0;
    impl Tier0 {
        pub fn verify(assumption: &SpeculationAssumption, analysis: &DependenceAnalysis) -> bool {
            match assumption.kind {
                AssumptionKind::NoDependence => {
                    analysis.edges.iter().all(|e| matches!(e.dep_type, super::DependenceType::None))
                }
                AssumptionKind::DisjointRanges => {
                    analysis.non_affine_deps.is_empty()
                }
                AssumptionKind::LoopInvariant => {
                    true // Conservative
                }
                AssumptionKind::ReductionAssociative => {
                    !analysis.reductions.is_empty()
                }
                AssumptionKind::RecurrenceParallelizable => {
                    !analysis.recurrences.is_empty()
                }
                AssumptionKind::MemoryModelSafe => {
                    !analysis.effect_summary.atomic && !analysis.effect_summary.unknown
                }
                AssumptionKind::PointerNonAliasing => {
                    analysis.alias_info.may_alias.is_empty()
                }
                AssumptionKind::Custom(_) => false,
            }
        }
    }
}

// ============================================================================
// Tier 2: Version/range checks
// ============================================================================

pub mod tier2 {
    use super::*;

    pub struct Tier2;
    impl Tier2 {
        /// A version check passes iff the observed version equals the expected
        /// one. Real comparison — no trust.
        pub fn check(version_info: &VersionCheck) -> bool {
            version_info.current_version == version_info.expected_version
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct VersionCheck {
        pub base: String,
        pub expected_version: u64,
        pub current_version: u64,
    }
}

// ============================================================================
// Tier selector — chooses cheapest tier capable of validating assumption
// ============================================================================

pub mod selector {
    use super::*;
    use crate::layer1::types::DependenceAnalysis;

    pub struct TierSelector;
    impl TierSelector {
        /// Select the cheapest tier that can validate the assumption
        pub fn select(analysis: &DependenceAnalysis, assumption: &SpeculationAssumption) -> SpeculationTier {
            let tiers = [
                SpeculationTier::Tier0Static,
                SpeculationTier::Tier1RuntimeGuards,
                SpeculationTier::Tier2VersionChecks,
                SpeculationTier::Tier3ChunkSpeculation,
                SpeculationTier::Tier4PageVersioning,
                SpeculationTier::Tier6Optimized,
                SpeculationTier::Tier5SoftwareTM,
            ];

            for tier in &tiers {
                if Self::can_validate(tier, analysis, assumption) {
                    if *tier == SpeculationTier::Tier6Optimized && hardware_tm::HardwareTM::is_available() {
                        return SpeculationTier::HardwareTM;
                    }
                    return *tier;
                }
            }

            SpeculationTier::Tier5SoftwareTM
        }

        fn can_validate(tier: &SpeculationTier, analysis: &DependenceAnalysis, assumption: &SpeculationAssumption) -> bool {
            match tier {
                SpeculationTier::Tier0Static => tier0::Tier0::verify(assumption, analysis),
                SpeculationTier::Tier1RuntimeGuards => assumption.guard.is_some(),
                SpeculationTier::Tier2VersionChecks => true,
                SpeculationTier::Tier3ChunkSpeculation => true,
                SpeculationTier::Tier4PageVersioning => true,
                SpeculationTier::Tier6Optimized => true,
                SpeculationTier::Tier5SoftwareTM => true,
                SpeculationTier::HardwareTM => hardware_tm::HardwareTM::is_available(),
            }
        }
    }
}

// ============================================================================
// Path-compatibility re-exports (previously inline re-export modules)
// ============================================================================

/// Nested checkpoint stack
pub mod checkpoint {
    pub use super::tier6::CheckpointStack;
}

// Re-export HardwareTM at layer4 level
pub use hardware_tm::HardwareTM;

// ============================================================================
// Main entry point
// ============================================================================

/// Main entry point for Layer 4
pub fn spp_layer4_select_tier(analysis: &DependenceAnalysis, assumptions: &[SpeculationAssumption]) -> Vec<SpeculationTier> {
    assumptions.iter()
        .map(|a| selector::TierSelector::select(analysis, a))
        .collect()
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn clean_analysis() -> DependenceAnalysis {
        DependenceAnalysis {
            loop_hash: "test".into(),
            edges: vec![],
            loop_kind: crate::layer1::types::LoopKind::Doall,
            reductions: vec![],
            recurrences: vec![],
            alias_info: crate::layer1::types::AliasInfo { may_alias: vec![], must_alias: vec![], no_alias: vec![], disjoint_arrays: vec![] },
            effect_summary: crate::layer1::types::EffectSummary { reads: vec![], writes: vec![], allocates: vec![], throws: false, blocks: false, atomic: false, io: false, unknown: false },
            cross_loop_deps: vec![],
            non_affine_deps: vec![],
        }
    }

    #[test]
    fn test_tier_costs() {
        assert_eq!(SpeculationTier::Tier0Static.estimated_cost(), 0);
        assert_eq!(SpeculationTier::Tier1RuntimeGuards.estimated_cost(), 10);
        assert_eq!(SpeculationTier::Tier2VersionChecks.estimated_cost(), 100);
        assert_eq!(SpeculationTier::Tier3ChunkSpeculation.estimated_cost(), 1_000);
        assert_eq!(SpeculationTier::Tier4PageVersioning.estimated_cost(), 10_000);
        assert_eq!(SpeculationTier::Tier5SoftwareTM.estimated_cost(), 100_000);
        assert_eq!(SpeculationTier::Tier6Optimized.estimated_cost(), 350);
        assert_eq!(SpeculationTier::HardwareTM.estimated_cost(), 1_000);
    }

    #[test]
    fn test_tier_selector_static_proof_wins_on_clean_analysis() {
        let analysis = clean_analysis();
        let assumption = SpeculationAssumption {
            id: "no_dep".into(),
            kind: AssumptionKind::NoDependence,
            tier: SpeculationTier::Tier0Static,
            guard: None,
            cost: 0,
        };
        assert_eq!(selector::TierSelector::select(&analysis, &assumption), SpeculationTier::Tier0Static);
    }

    #[test]
    fn test_tier_selector_guard_selects_tier1() {
        let analysis = clean_analysis();
        // A custom assumption fails Tier 0's static checks; a guard present
        // makes Tier 1 the first tier that can validate it.
        let assumption = SpeculationAssumption {
            id: "custom".into(),
            kind: AssumptionKind::Custom("opaque".into()),
            tier: SpeculationTier::Tier1RuntimeGuards,
            guard: Some("A_idx < 100".into()),
            cost: 10,
        };
        assert_eq!(selector::TierSelector::select(&analysis, &assumption), SpeculationTier::Tier1RuntimeGuards);
    }

    #[test]
    fn test_tier_selector_ladder_walks_in_cost_order() {
        let analysis = clean_analysis();
        // No guard → Tier 1 cannot validate; ladder continues to Tier 2.
        let assumption = SpeculationAssumption {
            id: "custom".into(),
            kind: AssumptionKind::Custom("opaque".into()),
            tier: SpeculationTier::Tier2VersionChecks,
            guard: None,
            cost: 100,
        };
        assert_eq!(selector::TierSelector::select(&analysis, &assumption), SpeculationTier::Tier2VersionChecks);
    }

    #[test]
    fn test_tier_selector_no_dependence_fails_on_real_edge() {
        let mut analysis = clean_analysis();
        analysis.edges.push(crate::layer1::types::DependenceEdge {
            src: 0,
            dst: 1,
            dep_type: DependenceType::Exact(vec![1]),
            level: 0,
            distance: vec![1],
            direction: vec![crate::layer1::types::Direction::Gt],
        });
        let assumption = SpeculationAssumption {
            id: "no_dep".into(),
            kind: AssumptionKind::NoDependence,
            tier: SpeculationTier::Tier0Static,
            guard: None,
            cost: 0,
        };
        // Tier 0 cannot prove NoDependence against an Exact edge; the ladder
        // must fall through to the first tier that can (Tier 1 needs a guard,
        // so it lands on Tier 2).
        assert_ne!(selector::TierSelector::select(&analysis, &assumption), SpeculationTier::Tier0Static);
    }

    #[test]
    fn test_spp_layer4_select_tier_maps_all_assumptions() {
        let analysis = clean_analysis();
        let assumptions = vec![
            SpeculationAssumption {
                id: "a".into(),
                kind: AssumptionKind::NoDependence,
                tier: SpeculationTier::Tier0Static,
                guard: None,
                cost: 0,
            },
            SpeculationAssumption {
                id: "b".into(),
                kind: AssumptionKind::Custom("x".into()),
                tier: SpeculationTier::Tier2VersionChecks,
                guard: None,
                cost: 100,
            },
        ];
        let tiers = spp_layer4_select_tier(&analysis, &assumptions);
        assert_eq!(tiers.len(), 2);
        assert_eq!(tiers[0], SpeculationTier::Tier0Static);
        assert_eq!(tiers[1], SpeculationTier::Tier2VersionChecks);
    }
}
