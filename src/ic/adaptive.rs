// JX-VM Adaptive IC States — M5 Conditional Expansion (BASELINE.md §M5)
//
// Adaptive inline cache state machine with recompilation triggers.
// Integrates with FeedbackVector for policy decisions.

use crate::ic::feedback::{FeedbackVector, FeedbackSlot, TypeFeedback};
use crate::ssa::braun::FId;
use crate::ssa::ShapeId;

/// Handler kind for IC fast path (mirrors vm_ic::IcHandlerKind).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IcHandler {
    /// Direct property load at fixed offset.
    LoadOffset { offset: usize },
    /// Direct property store at fixed offset.
    StoreOffset { offset: usize },
    /// Direct call target.
    CallTarget { target: FId },
    /// Generic semantic helper fallback.
    Generic,
}

/// Adaptive IC state machine.
///
/// Extends the basic mono/poly/mega ladder with explicit deoptimized state
/// and recompilation tracking for the adaptive compilation trial.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdaptiveIcState {
    /// No feedback recorded yet.
    Uninitialized,
    /// One shape observed, fast path cached.
    Monomorphic { shape: ShapeId, handler: IcHandler },
    /// Multiple shapes observed (bounded), fast path for each.
    Polymorphic { shapes: Vec<ShapeId>, handlers: Vec<IcHandler>, max: usize },
    /// Too many shapes: always falls back to generic helper.
    Megamorphic,
    /// Deoptimized due to failed speculation; reason recorded.
    Deoptimized { reason: String },
}

impl AdaptiveIcState {
    /// Get the kind of this state (for logging/transitions).
    pub fn kind(&self) -> AdaptiveIcStateKind {
        match self {
            AdaptiveIcState::Uninitialized => AdaptiveIcStateKind::Uninitialized,
            AdaptiveIcState::Monomorphic { .. } => AdaptiveIcStateKind::Monomorphic,
            AdaptiveIcState::Polymorphic { .. } => AdaptiveIcStateKind::Polymorphic,
            AdaptiveIcState::Megamorphic => AdaptiveIcStateKind::Megamorphic,
            AdaptiveIcState::Deoptimized { .. } => AdaptiveIcStateKind::Deoptimized,
        }
    }

    /// Get the shapes currently cached (empty for uninitialized/megamorphic/deoptimized).
    pub fn cached_shapes(&self) -> Vec<ShapeId> {
        match self {
            AdaptiveIcState::Monomorphic { shape, .. } => vec![*shape],
            AdaptiveIcState::Polymorphic { shapes, .. } => shapes.clone(),
            _ => Vec::new(),
        }
    }

    /// Check if this state has a fast path for the given shape.
    pub fn has_fast_path(&self, shape: ShapeId) -> bool {
        match self {
            AdaptiveIcState::Monomorphic { shape: s, .. } => *s == shape,
            AdaptiveIcState::Polymorphic { shapes, .. } => shapes.contains(&shape),
            _ => false,
        }
    }

    /// Get the handler for a shape if cached.
    pub fn get_handler(&self, shape: ShapeId) -> Option<IcHandler> {
        match self {
            AdaptiveIcState::Monomorphic { shape: s, handler } if *s == shape => Some(handler.clone()),
            AdaptiveIcState::Polymorphic { shapes, handlers, .. } => {
                shapes.iter().position(|s| *s == shape).map(|i| handlers[i].clone())
            }
            _ => None,
        }
    }

    /// Check if this state is terminal (megamorphic or deoptimized).
    pub fn is_terminal(&self) -> bool {
        matches!(self, AdaptiveIcState::Megamorphic | AdaptiveIcState::Deoptimized { .. })
    }
}

/// Coarse state kind for transition logging.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdaptiveIcStateKind {
    Uninitialized,
    Monomorphic,
    Polymorphic,
    Megamorphic,
    Deoptimized,
}

/// One adaptive IC site with recompilation tracking.
#[derive(Debug, Clone)]
pub struct AdaptiveIcSite {
    /// Unique site identifier.
    pub site_id: u32,
    /// Current adaptive state.
    pub state: AdaptiveIcState,
    /// Feedback vector for this site (shared with VM).
    pub feedback: FeedbackVector,
    /// Number of times this site has triggered recompilation.
    pub recompilation_count: u32,
    /// Bounded transition log for debugging.
    transition_log: Vec<(AdaptiveIcStateKind, AdaptiveIcStateKind)>,
}

impl AdaptiveIcSite {
    /// Maximum polymorphic entries before going megamorphic.
    pub const POLY_MAX: usize = 4;

    /// Maximum transition log entries.
    const MAX_TRANSITION_LOG: usize = 64;

    /// Create a new adaptive IC site.
    pub fn new(site_id: u32, max_poly: usize) -> Self {
        Self {
            site_id,
            state: AdaptiveIcState::Uninitialized,
            feedback: FeedbackVector::new(max_poly * 2), // Extra capacity for type feedback
            recompilation_count: 0,
            transition_log: Vec::new(),
        }
    }

    /// Record a cache hit for the given shape.
    pub fn record_hit(&mut self, shape: ShapeId) {
        // Update feedback vector
        self.feedback.record_shape(0, shape);
        
        // State-specific handling
        match &self.state {
            AdaptiveIcState::Monomorphic { shape: s, .. } if *s == shape => {
                // Hit in monomorphic: nothing to do
            }
            AdaptiveIcState::Polymorphic { shapes, .. } if shapes.contains(&shape) => {
                // Hit in polymorphic: nothing to do
            }
            _ => {
                // Miss in current state - will be handled by record_miss
            }
        }
    }

    /// Record a cache miss for the given shape.
    ///
    /// Drives state transitions: uninitialized -> mono -> poly -> mega.
    /// Also handles deoptimized state (stays deoptimized).
    pub fn record_miss(&mut self, shape: ShapeId) {
        // Update feedback vector
        self.feedback.record_shape(0, shape);

        let old_kind = self.state.kind();
        self.state = match std::mem::replace(&mut self.state, AdaptiveIcState::Uninitialized) {
            AdaptiveIcState::Uninitialized => {
                // First observation: become monomorphic with generic handler
                AdaptiveIcState::Monomorphic {
                    shape,
                    handler: IcHandler::Generic,
                }
            }
            AdaptiveIcState::Monomorphic { shape: s, handler } => {
                if s == shape {
                    // Same shape re-observed (e.g., after invalidation): refresh
                    AdaptiveIcState::Monomorphic { shape, handler }
                } else {
                    // Second shape: become polymorphic
                    AdaptiveIcState::Polymorphic {
                        shapes: vec![s, shape],
                        handlers: vec![handler, IcHandler::Generic],
                        max: Self::POLY_MAX,
                    }
                }
            }
            AdaptiveIcState::Polymorphic { mut shapes, mut handlers, max } => {
                if let Some(idx) = shapes.iter().position(|s| *s == shape) {
                    // Existing shape: refresh handler (keep generic for now)
                    handlers[idx] = IcHandler::Generic;
                    AdaptiveIcState::Polymorphic { shapes, handlers, max }
                } else if shapes.len() < max {
                    // Room for more: add to polymorphic
                    shapes.push(shape);
                    handlers.push(IcHandler::Generic);
                    AdaptiveIcState::Polymorphic { shapes, handlers, max }
                } else {
                    // Bound exceeded: go megamorphic
                    AdaptiveIcState::Megamorphic
                }
            }
            AdaptiveIcState::Megamorphic => AdaptiveIcState::Megamorphic,
            AdaptiveIcState::Deoptimized { reason } => {
                // Stay deoptimized, but record the miss in feedback
                AdaptiveIcState::Deoptimized { reason }
            }
        };

        let new_kind = self.state.kind();
        if new_kind != old_kind {
            self.log_transition(old_kind, new_kind);
        }
    }

    /// Specialize the handler for a shape (called after successful generic execution).
    pub fn specialize(&mut self, shape: ShapeId, handler: IcHandler) {
        self.state = match std::mem::replace(&mut self.state, AdaptiveIcState::Uninitialized) {
            AdaptiveIcState::Monomorphic { shape: s, .. } if s == shape => {
                AdaptiveIcState::Monomorphic { shape, handler }
            }
            AdaptiveIcState::Polymorphic { mut shapes, mut handlers, max } => {
                if let Some(idx) = shapes.iter().position(|s| *s == shape) {
                    handlers[idx] = handler;
                }
                AdaptiveIcState::Polymorphic { shapes, handlers, max }
            }
            other => other,
        };
    }

    /// Check if this site should trigger recompilation.
    ///
    /// Triggers when:
    /// - Polymorphic site exceeds a threshold of distinct shapes
    /// - Megamorphic site has high hit count (indicating optimization opportunity)
    /// - Deoptimized state with new feedback
    pub fn should_recompile(&self) -> bool {
        match &self.state {
            AdaptiveIcState::Polymorphic { shapes, max, .. } => {
                // Recompile if we're near the polymorphic bound
                shapes.len() >= max.saturating_sub(1)
            }
            AdaptiveIcState::Megamorphic => {
                // Recompile if megamorphic but feedback shows stable types
                self.feedback.total_hits() > 10000
            }
            AdaptiveIcState::Deoptimized { .. } => {
                // Recompile if we have new feedback after deopt
                self.feedback.total_hits() > 100
            }
            _ => false,
        }
    }

    /// Transition the state machine (explicit transition for recompilation).
    pub fn transition(&mut self) {
        let old_kind = self.state.kind();
        self.state = match std::mem::replace(&mut self.state, AdaptiveIcState::Uninitialized) {
            AdaptiveIcState::Monomorphic { shape, handler } => {
                // On recompilation, try to go polymorphic with more capacity
                AdaptiveIcState::Polymorphic {
                    shapes: vec![shape],
                    handlers: vec![handler],
                    max: Self::POLY_MAX * 2, // Increased capacity after recompile
                }
            }
            AdaptiveIcState::Polymorphic { shapes, handlers, max } => {
                // Increase polymorphic capacity
                AdaptiveIcState::Polymorphic {
                    shapes,
                    handlers,
                    max: max * 2,
                }
            }
            AdaptiveIcState::Megamorphic => {
                // After recompilation, try polymorphic again with larger bound
                AdaptiveIcState::Polymorphic {
                    shapes: Vec::new(),
                    handlers: Vec::new(),
                    max: Self::POLY_MAX * 4,
                }
            }
            AdaptiveIcState::Deoptimized { reason } => {
                // After deopt recompilation, start fresh
                AdaptiveIcState::Uninitialized
            }
            AdaptiveIcState::Uninitialized => AdaptiveIcState::Uninitialized,
        };

        let new_kind = self.state.kind();
        if new_kind != old_kind {
            self.log_transition(old_kind, new_kind);
        }
        self.recompilation_count = self.recompilation_count.saturating_add(1);
    }

    /// Deoptimize this site with a reason.
    pub fn deoptimize(&mut self, reason: String) {
        let old_kind = self.state.kind();
        self.state = AdaptiveIcState::Deoptimized { reason };
        let new_kind = self.state.kind();
        if new_kind != old_kind {
            self.log_transition(old_kind, new_kind);
        }
    }

    /// Invalidate a specific shape (e.g., prototype change).
    pub fn invalidate_shape(&mut self, shape: ShapeId) {
        let old_kind = self.state.kind();
        self.state = match std::mem::replace(&mut self.state, AdaptiveIcState::Uninitialized) {
            AdaptiveIcState::Monomorphic { shape: s, handler } => {
                if s == shape {
                    AdaptiveIcState::Uninitialized
                } else {
                    AdaptiveIcState::Monomorphic { shape: s, handler }
                }
            }
            AdaptiveIcState::Polymorphic { shapes, handlers, max } => {
                let mut new_shapes = Vec::new();
                let mut new_handlers = Vec::new();
                for (s, h) in shapes.into_iter().zip(handlers.into_iter()) {
                    if s != shape {
                        new_shapes.push(s);
                        new_handlers.push(h);
                    }
                }
                match new_shapes.len() {
                    0 => AdaptiveIcState::Uninitialized,
                    1 => AdaptiveIcState::Monomorphic {
                        shape: new_shapes[0],
                        handler: new_handlers[0].clone(),
                    },
                    _ => AdaptiveIcState::Polymorphic {
                        shapes: new_shapes,
                        handlers: new_handlers,
                        max,
                    },
                }
            }
            other => other,
        };

        let new_kind = self.state.kind();
        if new_kind != old_kind {
            self.log_transition(old_kind, new_kind);
        }
    }

    /// Log a state transition (bounded).
    fn log_transition(&mut self, from: AdaptiveIcStateKind, to: AdaptiveIcStateKind) {
        if self.transition_log.len() >= Self::MAX_TRANSITION_LOG {
            self.transition_log.remove(0);
        }
        self.transition_log.push((from, to));
    }

    /// Get the transition log.
    pub fn transition_log(&self) -> &[(AdaptiveIcStateKind, AdaptiveIcStateKind)] {
        &self.transition_log
    }

    /// Get the current state kind.
    pub fn state_kind(&self) -> AdaptiveIcStateKind {
        self.state.kind()
    }
}

impl Default for AdaptiveIcSite {
    fn default() -> Self {
        Self::new(0, Self::POLY_MAX)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(n: u16) -> ShapeId {
        ShapeId(n)
    }

    fn fid(n: u32) -> FId {
        FId(n)
    }

    #[test]
    fn test_adaptive_ic_transitions() {
        let mut site = AdaptiveIcSite::new(1, 4);

        // Uninitialized -> Monomorphic on first miss
        site.record_miss(shape(1));
        assert_eq!(site.state_kind(), AdaptiveIcStateKind::Monomorphic);
        assert_eq!(site.state.cached_shapes(), vec![shape(1)]);

        // Monomorphic -> Polymorphic on second shape
        site.record_miss(shape(2));
        assert_eq!(site.state_kind(), AdaptiveIcStateKind::Polymorphic);
        assert_eq!(site.state.cached_shapes(), vec![shape(1), shape(2)]);

        // Polymorphic up to bound
        site.record_miss(shape(3));
        site.record_miss(shape(4));
        assert_eq!(site.state_kind(), AdaptiveIcStateKind::Polymorphic);
        assert_eq!(site.state.cached_shapes().len(), 4);

        // Beyond bound -> Megamorphic
        site.record_miss(shape(5));
        assert_eq!(site.state_kind(), AdaptiveIcStateKind::Megamorphic);
        assert!(site.state.cached_shapes().is_empty());
    }

    #[test]
    fn test_adaptive_ic_specialize() {
        let mut site = AdaptiveIcSite::new(1, 4);

        site.record_miss(shape(1));
        assert_eq!(site.state_kind(), AdaptiveIcStateKind::Monomorphic);

        // Specialize the handler
        site.specialize(shape(1), IcHandler::LoadOffset { offset: 8 });
        
        match &site.state {
            AdaptiveIcState::Monomorphic { handler, .. } => {
                assert_eq!(*handler, IcHandler::LoadOffset { offset: 8 });
            }
            _ => panic!("expected monomorphic"),
        }
    }

    #[test]
    fn test_adaptive_ic_should_recompile() {
        let mut site = AdaptiveIcSite::new(1, 4);

        // Monomorphic: should not recompile
        site.record_miss(shape(1));
        assert!(!site.should_recompile());

        // Near polymorphic bound: should recompile
        site.record_miss(shape(2));
        site.record_miss(shape(3));
        site.record_miss(shape(4)); // At bound (4)
        assert!(site.should_recompile());

        // Megamorphic with high hits: should recompile
        let mut site2 = AdaptiveIcSite::new(2, 4);
        for i in 1..=5 {
            site2.record_miss(shape(i));
        }
        assert_eq!(site2.state_kind(), AdaptiveIcStateKind::Megamorphic);
        assert!(!site2.should_recompile()); // Not enough hits yet

        // Add hits
        for _ in 0..15000 {
            site2.record_hit(shape(1));
        }
        assert!(site2.should_recompile());
    }

    #[test]
    fn test_adaptive_ic_transition_on_recompile() {
        let mut site = AdaptiveIcSite::new(1, 4);

        // Drive to polymorphic near bound
        for i in 1..=4 {
            site.record_miss(shape(i));
        }
        assert_eq!(site.state_kind(), AdaptiveIcStateKind::Polymorphic);
        assert!(site.should_recompile());

        // Transition on recompilation
        site.transition();
        assert_eq!(site.recompilation_count, 1);
        
        // Should have increased polymorphic capacity
        match &site.state {
            AdaptiveIcState::Polymorphic { max, .. } => {
                assert_eq!(*max, 8); // Doubled from 4
            }
            _ => panic!("expected polymorphic after transition"),
        }
    }

    #[test]
    fn test_adaptive_ic_deoptimize() {
        let mut site = AdaptiveIcSite::new(1, 4);

        site.record_miss(shape(1));
        site.record_miss(shape(2));
        assert_eq!(site.state_kind(), AdaptiveIcStateKind::Polymorphic);

        // Deoptimize
        site.deoptimize("guard failure".to_string());
        assert_eq!(site.state_kind(), AdaptiveIcStateKind::Deoptimized);

        match &site.state {
            AdaptiveIcState::Deoptimized { reason } => {
                assert_eq!(reason, "guard failure");
            }
            _ => panic!("expected deoptimized"),
        }

        // Deoptimized state stays deoptimized on misses
        site.record_miss(shape(3));
        assert_eq!(site.state_kind(), AdaptiveIcStateKind::Deoptimized);

        // But should recompile if enough feedback
        for _ in 0..200 {
            site.record_hit(shape(1));
        }
        assert!(site.should_recompile());

        // Transition from deoptimized goes back to uninitialized
        site.transition();
        assert_eq!(site.state_kind(), AdaptiveIcStateKind::Uninitialized);
    }

    #[test]
    fn test_adaptive_ic_invalidate_shape() {
        let mut site = AdaptiveIcSite::new(1, 4);

        site.record_miss(shape(1));
        site.record_miss(shape(2));
        site.record_miss(shape(3));
        assert_eq!(site.state.cached_shapes().len(), 3);

        // Invalidate middle shape
        site.invalidate_shape(shape(2));
        assert_eq!(site.state.cached_shapes().len(), 2);
        assert!(site.state.cached_shapes().contains(&shape(1)));
        assert!(site.state.cached_shapes().contains(&shape(3)));
        assert!(!site.state.cached_shapes().contains(&shape(2)));

        // Invalidate remaining shapes
        site.invalidate_shape(shape(1));
        site.invalidate_shape(shape(3));
        assert_eq!(site.state_kind(), AdaptiveIcStateKind::Uninitialized);
    }

    #[test]
    fn test_adaptive_ic_megamorphic_fallback() {
        let mut site = AdaptiveIcSite::new(1, 4);

        // Drive to megamorphic
        for i in 1..=5 {
            site.record_miss(shape(i));
        }
        assert_eq!(site.state_kind(), AdaptiveIcStateKind::Megamorphic);

        // All lookups miss (no fast path)
        assert!(!site.state.has_fast_path(shape(1)));
        assert!(!site.state.has_fast_path(shape(99)));
        assert_eq!(site.state.get_handler(shape(1)), None);

        // But feedback still records
        // Note: record_miss already recorded 5 hits (one per shape)
        site.record_hit(shape(1));
        assert_eq!(site.feedback.total_hits(), 6); // 5 from record_miss + 1 from record_hit
    }

    #[test]
    fn test_transition_log_bounded() {
        let mut site = AdaptiveIcSite::new(1, 4);

        // Generate many transitions
        for i in 0..200 {
            site.record_miss(shape((i % 3 + 1) as u16));
            site.invalidate_shape(shape((i % 3 + 1) as u16));
        }

        // Log should be bounded
        assert!(site.transition_log().len() <= 64);
    }

    #[test]
    fn test_failed_trial_leaves_release_usable() {
        // Even if adaptive IC goes through many deoptimizations/recompilations,
        // the basic IC functionality (guard + generic fallback) remains.

        let mut site = AdaptiveIcSite::new(1, 4);

        // Many deoptimization cycles
        for cycle in 0..10 {
            site.record_miss(shape(1));
            site.record_miss(shape(2));
            site.deoptimize(format!("cycle {}", cycle));
            assert_eq!(site.state_kind(), AdaptiveIcStateKind::Deoptimized);
            
            // Transition back
            site.transition();
            assert_eq!(site.state_kind(), AdaptiveIcStateKind::Uninitialized);
        }

        // Basic functionality still works
        site.record_miss(shape(1));
        assert_eq!(site.state_kind(), AdaptiveIcStateKind::Monomorphic);
        assert!(site.state.has_fast_path(shape(1)));
        assert!(!site.state.has_fast_path(shape(2)));

        // Generic fallback always available
        assert_eq!(site.state.get_handler(shape(99)), None);
    }
}