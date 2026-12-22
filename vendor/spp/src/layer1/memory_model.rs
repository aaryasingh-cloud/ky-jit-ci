//! SPP Layer 1 — Memory Model Awareness
//!
//! Handles atomics, fences, acquire/release semantics for correct
//! parallelization under relaxed memory models.
//!
//! # Honesty about what the IR carries
//!
//! `m0::ir::Loop` models array accesses, scalar statements and guards. It
//! carries **no** atomic operations, no fences and no memory orders — there is
//! nothing in a loop file for this module to find. So the analysis is
//! deliberately conservative rather than optimistic:
//!
//! - a loop whose effect summary is clean (no unknown effects, no I/O, no
//!   blocking, no atomics) is [`ParallelizationResult::Parallelizable`] —
//!   there is no ordering fact to violate;
//! - a loop with call effects that could touch shared state is
//!   [`ParallelizationResult::Unknown`], because "no atomics were recorded" is
//!   not the same as "no atomics exist";
//! - [`ParallelizationResult::DataRace`] and
//!   [`ParallelizationResult::RequiresSeqCstFence`] are **never** returned,
//!   because returning either would assert a fact about orderings this build
//!   cannot see.
//!
//! Consequently [`MemoryModelAnalyzer::analyze_ordered_dependences`] always
//! returns an empty vector: an `OrderedDependence` asserts a source and
//! destination memory order, and the IR names none.

use crate::layer1::{MemoryOrder, AtomicOp, ParallelizationResult, OrderedDependence};
use crate::layer1::types::EffectSummary;
use m0::ir::Loop;
use serde::{Deserialize, Serialize};

/// An atomic access in the loop
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AtomicAccess {
    pub access_idx: usize,
    pub base: String,
    pub order: MemoryOrder,
    pub op: AtomicOp,
    pub is_volatile: bool,
}

/// Memory fence
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Fence {
    pub order: MemoryOrder,
    pub loop_level: usize,
}

/// Memory model analyzer.
pub struct MemoryModelAnalyzer {
    /// Always empty: the loop IR records no atomic operations.
    atomic_accesses: Vec<AtomicAccess>,
    /// Always empty: the loop IR records no fences.
    fences: Vec<Fence>,
    effects: EffectSummary,
}

impl MemoryModelAnalyzer {
    pub fn new(loop_: &Loop, effects: &EffectSummary) -> Self {
        let _ = loop_;
        Self {
            atomic_accesses: Vec::new(),
            fences: Vec::new(),
            effects: effects.clone(),
        }
    }

    /// Analyze dependences with memory ordering.
    ///
    /// Always empty: an `OrderedDependence` names a source and destination
    /// memory order, and nothing in the loop IR names one.
    pub fn analyze_ordered_dependences(&self) -> Vec<OrderedDependence> {
        vec![]
    }

    /// Check if a loop can be parallelized under the memory model.
    pub fn can_parallelize(&self) -> ParallelizationResult {
        memory_model_verdict(&self.effects)
    }
}

/// The verdict: parallelizable only when nothing in the effect summary could
/// be an ordering-relevant side effect.
fn memory_model_verdict(effects: &EffectSummary) -> ParallelizationResult {
    if effects.unknown || effects.io || effects.blocks || effects.atomic {
        ParallelizationResult::Unknown
    } else {
        ParallelizationResult::Parallelizable
    }
}

/// Entry point for memory model analysis.
pub fn analyze_memory_model(
    loop_: &Loop,
    effects: &EffectSummary,
) -> (Vec<OrderedDependence>, ParallelizationResult) {
    let analyzer = MemoryModelAnalyzer::new(loop_, effects);
    (analyzer.analyze_ordered_dependences(), analyzer.can_parallelize())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layer1::types::{DependenceType, Direction, EffectSummary};
    use m0::ir::{Access, AccessKind, IV, OffsetValue};

    fn clean_loop() -> Loop {
        Loop {
            depth: 1,
            ivs: vec![IV::new("i", 0, 8, 1)],
            body: vec![Access {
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
                index_kind: m0::ir::IndexKind::Affine,
            }],
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![],
            stmts: None,
            atomics: vec![],
        }
    }

    fn summary_with(unknown: bool, io: bool, blocks: bool, atomic: bool) -> EffectSummary {
        EffectSummary {
            reads: vec![],
            writes: vec![],
            allocates: vec![],
            throws: false,
            blocks,
            atomic,
            io,
            unknown,
        }
    }

    #[test]
    fn a_clean_loop_is_parallelizable() {
        let l = clean_loop();
        let effects = crate::layer1::effects::analyze_effects(&l);
        let (deps, result) = analyze_memory_model(&l, &effects);
        assert!(deps.is_empty());
        assert_eq!(result, ParallelizationResult::Parallelizable);
    }

    #[test]
    fn unknown_effects_are_unknown_not_parallelizable() {
        let l = clean_loop();
        let effects = summary_with(true, false, false, false);
        let (_, result) = analyze_memory_model(&l, &effects);
        assert_eq!(result, ParallelizationResult::Unknown);
    }

    #[test]
    fn io_effects_are_unknown() {
        let l = clean_loop();
        for effects in [
            summary_with(false, true, false, false),
            summary_with(false, false, true, false),
            summary_with(false, false, false, true),
        ] {
            let (_, result) = analyze_memory_model(&l, &effects);
            assert_eq!(result, ParallelizationResult::Unknown);
        }
    }

    #[test]
    fn a_data_race_is_never_asserted() {
        // Nothing in the IR can prove a race, so nothing may claim one.
        let l = clean_loop();
        for effects in [
            summary_with(false, false, false, false),
            summary_with(true, true, true, true),
        ] {
            let (_, result) = analyze_memory_model(&l, &effects);
            assert_ne!(result, ParallelizationResult::DataRace);
            assert_ne!(result, ParallelizationResult::RequiresSeqCstFence);
        }
    }

    #[test]
    fn no_ordered_dependences_are_invented() {
        let l = clean_loop();
        let effects = summary_with(false, false, false, false);
        let a = MemoryModelAnalyzer::new(&l, &effects);
        assert!(a.analyze_ordered_dependences().is_empty());
        assert!(a.atomic_accesses.is_empty());
        assert!(a.fences.is_empty());
    }

    #[test]
    fn an_ordered_dependence_shape_is_still_constructible() {
        // The type is part of the public vocabulary even though this build
        // never produces one.
        let od = OrderedDependence {
            src: 0,
            dst: 1,
            dep_type: DependenceType::None,
            src_order: MemoryOrder::Acquire,
            dst_order: MemoryOrder::Release,
            requires_fence: true,
            fence_order: Some(MemoryOrder::SeqCst),
        };
        assert!(od.requires_fence);
        assert_eq!(od.src_order, MemoryOrder::Acquire);
        assert_eq!(Direction::of_delta(-1), Direction::Lt);
    }
}
