// JX-VM Adaptive Compilation Controller — M5 Conditional Expansion (BASELINE.md §M5)
//
// Trial adaptive compilation. Add only against named limiting workload.
// Each feature improves preregistered end-to-end metric within code-size,
// metadata, latency limits. Failed trial leaves release path usable.

use crate::ic::feedback::FeedbackVector;
use crate::ssa::braun::FId;

/// Compilation tier for a function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompilationTier {
    /// Interpreted bytecode execution.
    Bytecode,
    /// Baseline native code (fast compilation, minimal optimization).
    BaselineNative,
    /// Optimizing native code (full optimization pipeline).
    OptimizingNative,
}

/// Reason for invalidation of compiled code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InvalidationReason {
    /// Shape guard failure (prototype change, property deletion).
    ShapeGuard,
    /// Type feedback changed (new type observed).
    TypeFeedback,
    /// Call target changed (new callee observed).
    CallTarget,
    /// Global world change (e.g., prototype mutation).
    WorldChange,
    /// Explicit invalidation (e.g., debugger, eval).
    Explicit,
    /// OSR exit triggered recompilation.
    OsrExit,
    /// Deoptimization due to failed speculation.
    Deopt,
}

/// Budget constraints for adaptive compilation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompilationBudget {
    /// Maximum total native code size across all compiled functions (bytes).
    pub max_code_size_bytes: usize,
    /// Maximum total metadata size (stack maps, unwind info, etc.) (bytes).
    pub max_metadata_bytes: usize,
    /// Maximum compilation latency per function (milliseconds).
    pub max_latency_ms: u64,
    /// Maximum number of native versions per function.
    pub max_versions_per_func: u32,
}

impl Default for CompilationBudget {
    fn default() -> Self {
        Self {
            max_code_size_bytes: 10 * 1024 * 1024, // 10 MB
            max_metadata_bytes: 2 * 1024 * 1024,   // 2 MB
            max_latency_ms: 50,                     // 50 ms per function
            max_versions_per_func: 3,
        }
    }
}

/// Status of budget check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetStatus {
    /// Within all limits.
    Ok,
    /// Approaching limits (warning threshold at 80%).
    Warning,
    /// One or more limits exceeded.
    Exceeded,
}

/// Per-function compilation state.
#[derive(Debug, Clone)]
struct FunctionCompilationState {
    /// Current compilation tier.
    tier: CompilationTier,
    /// Number of native versions compiled for this function.
    version_count: u32,
    /// Total code size of all versions (bytes).
    total_code_size: usize,
    /// Total metadata size of all versions (bytes).
    total_metadata_size: usize,
    /// Last compilation latency (ms).
    last_compile_latency_ms: u64,
    /// Invalidation cycle counter.
    invalidation_cycle: u32,
    /// Whether this function is currently being compiled.
    compiling: bool,
}

impl Default for FunctionCompilationState {
    fn default() -> Self {
        Self {
            tier: CompilationTier::Bytecode,
            version_count: 0,
            total_code_size: 0,
            total_metadata_size: 0,
            last_compile_latency_ms: 0,
            invalidation_cycle: 0,
            compiling: false,
        }
    }
}

/// Adaptive compilation controller.
///
/// Manages tier selection, invalidation, and budget enforcement for
/// the JX-VM adaptive compilation trial (M5).
pub struct AdaptiveController {
    /// Global feedback vector (shared across functions).
    pub feedback: FeedbackVector,
    /// Compilation budget constraints.
    pub compilation_budget: CompilationBudget,
    /// Global invalidation cycle counter.
    pub invalidation_cycles: u32,
    /// Maximum versions per function (from budget).
    pub version_budget: u32,
    /// Per-function compilation state.
    functions: std::collections::HashMap<FId, FunctionCompilationState>,
    /// Total code size across all functions.
    total_code_size: usize,
    /// Total metadata size across all functions.
    total_metadata_size: usize,
}

impl AdaptiveController {
    /// Create a new adaptive controller with the given budget.
    pub fn new(budget: CompilationBudget) -> Self {
        let version_budget = budget.max_versions_per_func;
        Self {
            feedback: FeedbackVector::with_default_capacity(),
            compilation_budget: budget,
            invalidation_cycles: 0,
            version_budget,
            functions: std::collections::HashMap::new(),
            total_code_size: 0,
            total_metadata_size: 0,
        }
    }

    /// Record execution feedback for a function at a specific site.
    pub fn record_execution(&mut self, func_id: FId, site: u32, feedback: crate::ic::feedback::FeedbackSlot) {
        // Record in the global feedback vector using proper methods
        if (site as usize) < self.feedback.capacity() {
            match feedback {
                crate::ic::feedback::FeedbackSlot::TypeFeedback { observed_type, count: _ } => {
                    self.feedback.record_type(site as usize, observed_type);
                }
                crate::ic::feedback::FeedbackSlot::ShapeFeedback { shape_id, count: _ } => {
                    self.feedback.record_shape(site as usize, shape_id);
                }
                crate::ic::feedback::FeedbackSlot::CallTargetFeedback { func_id, count: _ } => {
                    self.feedback.record_call_target(site as usize, func_id);
                }
                crate::ic::feedback::FeedbackSlot::BinaryOpFeedback { lhs_type, rhs_type, count: _ } => {
                    self.feedback.record_binary_op(site as usize, lhs_type, rhs_type);
                }
                crate::ic::feedback::FeedbackSlot::Empty => {
                    // No-op for empty
                }
            }
        }

        // Update function state
        let state = self.functions.entry(func_id).or_default();
        
        // Check if we should consider recompilation based on feedback
        if state.tier == CompilationTier::Bytecode {
            // Check if this function has hot feedback
            let hot_threshold = 1000;
            if self.feedback.total_hits() >= hot_threshold {
                // Mark as candidate for baseline compilation
                // Actual tier selection happens in should_recompile/select_tier
            }
        }
    }

    /// Check if a function should be recompiled based on feedback and budget.
    pub fn should_recompile(&self, func_id: FId) -> bool {
        let Some(state) = self.functions.get(&func_id) else {
            return false; // No state yet, don't recompile
        };

        // Don't recompile if already compiling
        if state.compiling {
            return false;
        }

        // Check version budget
        if state.version_count >= self.version_budget {
            return false;
        }

        // Check if feedback indicates recompilation is beneficial
        // For bytecode tier: recompile if we have significant feedback
        if state.tier == CompilationTier::Bytecode {
            return self.feedback.total_hits() >= 1000;
        }

        // For baseline: recompile to optimizing if we have type stability
        if state.tier == CompilationTier::BaselineNative {
            return self.feedback.total_hits() >= 10000;
        }

        // Optimizing tier: don't recompile further
        false
    }

    /// Select the appropriate compilation tier for a function.
    pub fn select_tier(&self, func_id: FId) -> CompilationTier {
        let Some(state) = self.functions.get(&func_id) else {
            return CompilationTier::Bytecode;
        };

        // If already at optimizing, stay there
        if state.tier == CompilationTier::OptimizingNative {
            return CompilationTier::OptimizingNative;
        }

        // If at baseline with enough feedback, go to optimizing
        if state.tier == CompilationTier::BaselineNative && self.feedback.total_hits() >= 10000 {
            return CompilationTier::OptimizingNative;
        }

        // If at bytecode with enough feedback, go to baseline
        if state.tier == CompilationTier::Bytecode && self.feedback.total_hits() >= 1000 {
            return CompilationTier::BaselineNative;
        }

        state.tier
    }

    /// Invalidate a function's compiled code.
    pub fn invalidate(&mut self, func_id: FId, reason: InvalidationReason) {
        self.invalidation_cycles = self.invalidation_cycles.saturating_add(1);
        
        if let Some(state) = self.functions.get_mut(&func_id) {
            state.invalidation_cycle = self.invalidation_cycles;
            
            // On invalidation, drop back to bytecode if we were native
            if state.tier != CompilationTier::Bytecode {
                state.tier = CompilationTier::Bytecode;
                state.version_count = 0;
                self.total_code_size = self.total_code_size.saturating_sub(state.total_code_size);
                self.total_metadata_size = self.total_metadata_size.saturating_sub(state.total_metadata_size);
                state.total_code_size = 0;
                state.total_metadata_size = 0;
            }
        }

        // Clear feedback for this function (simplified: clear all)
        // In a real implementation, we'd clear only relevant slots
        self.feedback.clear();
    }

    /// Register a newly compiled version of a function.
    pub fn register_compilation(
        &mut self,
        func_id: FId,
        tier: CompilationTier,
        code_size: usize,
        metadata_size: usize,
        latency_ms: u64,
    ) {
        let state = self.functions.entry(func_id).or_default();
        state.tier = tier;
        state.version_count = state.version_count.saturating_add(1);
        state.total_code_size = state.total_code_size.saturating_add(code_size);
        state.total_metadata_size = state.total_metadata_size.saturating_add(metadata_size);
        state.last_compile_latency_ms = latency_ms;
        state.compiling = false;

        self.total_code_size = self.total_code_size.saturating_add(code_size);
        self.total_metadata_size = self.total_metadata_size.saturating_add(metadata_size);
    }

    /// Mark a function as currently compiling.
    pub fn mark_compiling(&mut self, func_id: FId) {
        if let Some(state) = self.functions.get_mut(&func_id) {
            state.compiling = true;
        }
    }

    /// Check if the compilation budget is within limits.
    pub fn check_budget(&self) -> BudgetStatus {
        let code_ratio = if self.compilation_budget.max_code_size_bytes > 0 {
            self.total_code_size as f64 / self.compilation_budget.max_code_size_bytes as f64
        } else {
            0.0
        };
        let metadata_ratio = if self.compilation_budget.max_metadata_bytes > 0 {
            self.total_metadata_size as f64 / self.compilation_budget.max_metadata_bytes as f64
        } else {
            0.0
        };

        let max_ratio = code_ratio.max(metadata_ratio);

        if max_ratio >= 1.0 {
            BudgetStatus::Exceeded
        } else if max_ratio >= 0.8 {
            BudgetStatus::Warning
        } else {
            BudgetStatus::Ok
        }
    }

    /// Get the current tier of a function.
    pub fn get_tier(&self, func_id: FId) -> CompilationTier {
        self.functions.get(&func_id).map(|s| s.tier).unwrap_or(CompilationTier::Bytecode)
    }

    /// Get the version count for a function.
    pub fn get_version_count(&self, func_id: FId) -> u32 {
        self.functions.get(&func_id).map(|s| s.version_count).unwrap_or(0)
    }

    /// Get total code size.
    pub fn total_code_size(&self) -> usize {
        self.total_code_size
    }

    /// Get total metadata size.
    pub fn total_metadata_size(&self) -> usize {
        self.total_metadata_size
    }

    /// Get invalidation cycle count.
    pub fn invalidation_cycles(&self) -> u32 {
        self.invalidation_cycles
    }

    /// Reset the controller (for testing).
    pub fn reset(&mut self) {
        self.functions.clear();
        self.total_code_size = 0;
        self.total_metadata_size = 0;
        self.invalidation_cycles = 0;
        self.feedback.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fid(n: u32) -> FId {
        FId(n)
    }

    #[test]
    fn test_adaptive_controller_budget() {
        let budget = CompilationBudget {
            max_code_size_bytes: 1000,
            max_metadata_bytes: 500,
            max_latency_ms: 10,
            max_versions_per_func: 2,
        };
        let mut controller = AdaptiveController::new(budget);

        // Initially OK
        assert_eq!(controller.check_budget(), BudgetStatus::Ok);

        // Register a compilation within budget
        controller.register_compilation(fid(1), CompilationTier::BaselineNative, 400, 200, 5);
        assert_eq!(controller.check_budget(), BudgetStatus::Ok);

        // Register another compilation - still OK (800/1000 = 80% = Warning threshold)
        controller.register_compilation(fid(2), CompilationTier::BaselineNative, 400, 200, 5);
        assert_eq!(controller.check_budget(), BudgetStatus::Warning);

        // Exceed budget
        controller.register_compilation(fid(3), CompilationTier::BaselineNative, 300, 200, 5);
        assert_eq!(controller.check_budget(), BudgetStatus::Exceeded);
    }

    #[test]
    fn test_adaptive_tier_selection() {
        let mut controller = AdaptiveController::new(CompilationBudget::default());

        // New function starts at bytecode
        assert_eq!(controller.select_tier(fid(1)), CompilationTier::Bytecode);

        // Record enough feedback to trigger baseline
        for _ in 0..1500 {
            controller.record_execution(fid(1), 0, crate::ic::feedback::FeedbackSlot::TypeFeedback {
                observed_type: crate::ic::feedback::TypeFeedback::Int32,
                count: 1,
            });
        }

        // Should select baseline native
        assert_eq!(controller.select_tier(fid(1)), CompilationTier::BaselineNative);

        // Register baseline compilation
        controller.register_compilation(fid(1), CompilationTier::BaselineNative, 1000, 500, 10);

        // Record more feedback for optimizing
        for _ in 0..15000 {
            controller.record_execution(fid(1), 0, crate::ic::feedback::FeedbackSlot::TypeFeedback {
                observed_type: crate::ic::feedback::TypeFeedback::Int32,
                count: 1,
            });
        }

        // Should select optimizing native
        assert_eq!(controller.select_tier(fid(1)), CompilationTier::OptimizingNative);
    }

    #[test]
    fn test_adaptive_invalidation() {
        let mut controller = AdaptiveController::new(CompilationBudget::default());

        // Compile to baseline
        controller.register_compilation(fid(1), CompilationTier::BaselineNative, 1000, 500, 10);
        assert_eq!(controller.get_tier(fid(1)), CompilationTier::BaselineNative);
        assert_eq!(controller.get_version_count(fid(1)), 1);

        // Invalidate due to shape guard failure
        controller.invalidate(fid(1), InvalidationReason::ShapeGuard);

        // Should drop back to bytecode
        assert_eq!(controller.get_tier(fid(1)), CompilationTier::Bytecode);
        assert_eq!(controller.get_version_count(fid(1)), 0);
        assert_eq!(controller.invalidation_cycles(), 1);
    }

    #[test]
    fn test_version_budget_respected() {
        let budget = CompilationBudget {
            max_code_size_bytes: 100000,
            max_metadata_bytes: 100000,
            max_latency_ms: 100,
            max_versions_per_func: 2,
        };
        let mut controller = AdaptiveController::new(budget);

        // Record feedback to trigger recompilation
        for _ in 0..15000 {
            controller.record_execution(fid(1), 0, crate::ic::feedback::FeedbackSlot::TypeFeedback {
                observed_type: crate::ic::feedback::TypeFeedback::Int32,
                count: 1,
            });
        }

        // First compilation
        controller.register_compilation(fid(1), CompilationTier::BaselineNative, 1000, 500, 10);
        assert!(controller.should_recompile(fid(1)));

        // Second compilation
        controller.register_compilation(fid(1), CompilationTier::OptimizingNative, 2000, 1000, 20);
        assert!(!controller.should_recompile(fid(1))); // Version budget exhausted

        // Third compilation attempt should be rejected
        controller.register_compilation(fid(1), CompilationTier::OptimizingNative, 2000, 1000, 20);
        assert!(!controller.should_recompile(fid(1)));
    }

    #[test]
    fn test_failed_trial_leaves_release_usable() {
        // This test verifies that even if adaptive compilation fails
        // (e.g., budget exceeded, too many invalidations), the bytecode
        // path remains functional.

        let budget = CompilationBudget {
            max_code_size_bytes: 100, // Very small budget
            max_metadata_bytes: 100,
            max_latency_ms: 1,
            max_versions_per_func: 1,
        };
        let mut controller = AdaptiveController::new(budget);

        // Try to compile - will exceed budget immediately
        controller.register_compilation(fid(1), CompilationTier::BaselineNative, 200, 200, 10);
        
        // Budget exceeded
        assert_eq!(controller.check_budget(), BudgetStatus::Exceeded);

        // Tier selection is based on feedback, not budget.
        // The function was compiled to BaselineNative, so select_tier returns that.
        // The budget check is a separate concern for the compilation scheduler.
        assert_eq!(controller.select_tier(fid(1)), CompilationTier::BaselineNative);
        
        // Invalidation still works
        controller.invalidate(fid(1), InvalidationReason::Explicit);
        assert_eq!(controller.get_tier(fid(1)), CompilationTier::Bytecode);

        // Feedback recording still works
        controller.record_execution(fid(1), 0, crate::ic::feedback::FeedbackSlot::TypeFeedback {
            observed_type: crate::ic::feedback::TypeFeedback::Int32,
            count: 1,
        });
        assert_eq!(controller.feedback.total_hits(), 1);
    }
}