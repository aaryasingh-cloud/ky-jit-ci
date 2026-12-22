// JX-VM On-Stack Replacement (OSR) — M5 Conditional Expansion (BASELINE.md §M5, F7)
//
// OSR Admission: start with function entry + few explicit exits.
// Admit loop entry + adaptive compilation using whole-pipeline cost.

use std::collections::{HashMap, BTreeSet};
use crate::ir::pcssa::ids::{BlockId, ValueId};
use crate::ssa::braun::FId;

/// OSR entry point for a loop.
#[derive(Debug, Clone)]
pub struct OsrEntry {
    /// Function ID containing the loop.
    pub func_id: FId,
    /// Loop header block ID.
    pub loop_header_block: BlockId,
    /// Induction variables in the loop.
    pub induction_vars: Vec<ValueId>,
    /// Live values at the loop header (for state reconstruction).
    pub live_values: BTreeSet<ValueId>,
}

/// OSR exit point from native code back to bytecode.
#[derive(Debug, Clone)]
pub struct OsrExit {
    /// Function ID.
    pub func_id: FId,
    /// Exit block ID (where control returns to bytecode).
    pub exit_block: BlockId,
    /// Reason for the exit.
    pub reason: ExitReason,
}

/// Reason for OSR exit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExitReason {
    /// Loop completed normally (iteration count reached).
    LoopComplete,
    /// Exception thrown in native code.
    Exception,
    /// Deoptimization (failed speculation, guard failure).
    Deopt,
    /// Explicit exit (e.g., debugger, async yield).
    Explicit,
}

/// Whole-pipeline cost model for OSR admission decision.
#[derive(Debug, Clone, PartialEq)]
pub struct WholePipelineCost {
    /// Estimated compilation time (milliseconds).
    pub compile_time_ms: f64,
    /// Estimated native code size (bytes).
    pub code_size_bytes: usize,
    /// Estimated metadata size (stack maps, unwind info) (bytes).
    pub metadata_bytes: usize,
    /// Expected speedup factor over bytecode (1.0 = no speedup).
    pub expected_speedup: f64,
}

impl Default for WholePipelineCost {
    fn default() -> Self {
        Self {
            compile_time_ms: 0.0,
            code_size_bytes: 0,
            metadata_bytes: 0,
            expected_speedup: 1.0,
        }
    }
}

/// Error type for OSR operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OsrError {
    /// Loop entry already admitted.
    AlreadyAdmitted,
    /// Invalid loop header (not a loop header).
    InvalidLoopHeader,
    /// Cost model evaluation failed.
    CostEvaluationFailed,
    /// Budget exceeded for OSR compilation.
    BudgetExceeded,
    /// Function not found.
    FunctionNotFound,
}

/// OSR controller managing loop entry admission and exit handling.
pub struct OsrController {
    /// Admitted loop entries (func_id -> OsrEntry).
    pub loop_entries: HashMap<FId, OsrEntry>,
    /// Registered exit points.
    pub exit_points: Vec<OsrExit>,
    /// Whole-pipeline cost model.
    pub whole_pipeline_cost: WholePipelineCost,
    /// Minimum loop iteration count before OSR is considered.
    min_iterations_for_osr: u64,
    /// Maximum number of OSR entries per function.
    max_entries_per_func: usize,
}

impl OsrController {
    /// Create a new OSR controller with default settings.
    pub fn new() -> Self {
        Self {
            loop_entries: HashMap::new(),
            exit_points: Vec::new(),
            whole_pipeline_cost: WholePipelineCost::default(),
            min_iterations_for_osr: 1000,
            max_entries_per_func: 4,
        }
    }

    /// Create a new OSR controller with custom settings.
    pub fn with_config(min_iterations: u64, max_entries: usize) -> Self {
        Self {
            loop_entries: HashMap::new(),
            exit_points: Vec::new(),
            whole_pipeline_cost: WholePipelineCost::default(),
            min_iterations_for_osr: min_iterations,
            max_entries_per_func: max_entries,
        }
    }

    /// Admit a loop entry for OSR compilation.
    ///
    /// Returns Ok(()) if admitted, Err if already admitted or invalid.
    pub fn admit_loop_entry(&mut self, entry: OsrEntry) -> Result<(), OsrError> {
        // Check if already admitted for this function
        if self.loop_entries.contains_key(&entry.func_id) {
            // Check if we can add another entry for this function
            let count = self.loop_entries.values().filter(|e| e.func_id == entry.func_id).count();
            if count >= self.max_entries_per_func {
                return Err(OsrError::AlreadyAdmitted);
            }
        }

        // Validate loop header (in real implementation, check CFG)
        // For now, accept any BlockId

        // Evaluate cost
        let cost = self.evaluate_cost(&entry);
        if cost.compile_time_ms.is_nan() || cost.expected_speedup <= 1.0 {
            return Err(OsrError::CostEvaluationFailed);
        }

        // Check budget (simplified)
        if cost.code_size_bytes > 1_000_000 || cost.metadata_bytes > 500_000 {
            return Err(OsrError::BudgetExceeded);
        }

        self.loop_entries.insert(entry.func_id, entry);
        Ok(())
    }

    /// Admit an OSR exit point.
    pub fn admit_exit(&mut self, exit: OsrExit) -> Result<(), OsrError> {
        // Validate function exists in loop entries
        if !self.loop_entries.contains_key(&exit.func_id) {
            return Err(OsrError::FunctionNotFound);
        }

        self.exit_points.push(exit);
        Ok(())
    }

    /// Evaluate the whole-pipeline cost for an OSR entry.
    pub fn evaluate_cost(&self, entry: &OsrEntry) -> WholePipelineCost {
        // Simplified cost model based on loop characteristics
        let induction_count = entry.induction_vars.len();
        let live_count = entry.live_values.len();

        // Base compilation cost
        let base_compile_ms = 5.0;
        let per_induction_ms = 0.5;
        let per_live_ms = 0.2;

        let compile_time_ms = base_compile_ms
            + (induction_count as f64 * per_induction_ms)
            + (live_count as f64 * per_live_ms);

        // Code size estimate
        let base_code_size = 2000;
        let per_induction_bytes = 100;
        let per_live_bytes = 50;

        let code_size_bytes = base_code_size
            + (induction_count * per_induction_bytes)
            + (live_count * per_live_bytes);

        // Metadata size estimate
        let metadata_bytes = code_size_bytes / 4; // Rough estimate

        // Expected speedup based on loop characteristics
        // More induction variables and live values = more optimization opportunity
        let expected_speedup = 1.0 + (induction_count as f64 * 0.3) + (live_count as f64 * 0.1);

        WholePipelineCost {
            compile_time_ms,
            code_size_bytes,
            metadata_bytes,
            expected_speedup,
        }
    }

    /// Check if OSR should be triggered for a function at a given loop count.
    pub fn should_osr(&self, func_id: FId, loop_count: u64) -> bool {
        // Must have an admitted loop entry
        let Some(entry) = self.loop_entries.get(&func_id) else {
            return false;
        };

        // Must exceed minimum iteration threshold
        if loop_count < self.min_iterations_for_osr {
            return false;
        }

        // Check if we have a compiled OSR version available
        // (In real implementation, check if native code exists for this entry)
        // For now, assume it's available if admitted

        // Evaluate cost-benefit
        let cost = self.evaluate_cost(entry);
        if cost.expected_speedup <= 1.0 {
            return false;
        }

        // Check if compilation would complete before loop ends
        // (simplified: assume compilation is async and we check on next iteration)
        true
    }

    /// Get the OSR entry for a function, if admitted.
    pub fn get_entry(&self, func_id: FId) -> Option<&OsrEntry> {
        self.loop_entries.get(&func_id)
    }

    /// Get all exit points for a function.
    pub fn get_exits(&self, func_id: FId) -> Vec<&OsrExit> {
        self.exit_points.iter().filter(|e| e.func_id == func_id).collect()
    }

    /// Remove an OSR entry (e.g., on invalidation).
    pub fn remove_entry(&mut self, func_id: FId) -> Option<OsrEntry> {
        self.loop_entries.remove(&func_id)
    }

    /// Clear all OSR state for a function.
    pub fn clear_function(&mut self, func_id: FId) {
        self.loop_entries.remove(&func_id);
        self.exit_points.retain(|e| e.func_id != func_id);
    }

    /// Get the minimum iterations threshold.
    pub fn min_iterations(&self) -> u64 {
        self.min_iterations_for_osr
    }

    /// Set the minimum iterations threshold.
    pub fn set_min_iterations(&mut self, min: u64) {
        self.min_iterations_for_osr = min;
    }
}

impl Default for OsrController {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fid(n: u32) -> FId {
        FId(n)
    }

    fn block(n: u32) -> BlockId {
        BlockId(n)
    }

    fn value(n: u32) -> ValueId {
        ValueId(n)
    }

    #[test]
    fn test_osr_admission() {
        let mut controller = OsrController::new();

        let entry = OsrEntry {
            func_id: fid(1),
            loop_header_block: block(5),
            induction_vars: vec![value(1), value(2)],
            live_values: {
                let mut set = BTreeSet::new();
                set.insert(value(1));
                set.insert(value(2));
                set.insert(value(3));
                set
            },
        };

        // Admit the loop entry
        let result = controller.admit_loop_entry(entry.clone());
        assert!(result.is_ok());

        // Verify it's admitted
        assert!(controller.get_entry(fid(1)).is_some());
        assert_eq!(controller.get_entry(fid(1)).unwrap().func_id, fid(1));
    }

    #[test]
    fn test_osr_duplicate_admission() {
        let mut controller = OsrController::with_config(1000, 1); // Max 1 entry per func

        let entry1 = OsrEntry {
            func_id: fid(1),
            loop_header_block: block(5),
            induction_vars: vec![value(1)],
            live_values: BTreeSet::new(),
        };

        let entry2 = OsrEntry {
            func_id: fid(1),
            loop_header_block: block(10),
            induction_vars: vec![value(2)],
            live_values: BTreeSet::new(),
        };

        // First admission succeeds
        assert!(controller.admit_loop_entry(entry1).is_ok());

        // Second admission for same function fails (max 1)
        assert_eq!(controller.admit_loop_entry(entry2), Err(OsrError::AlreadyAdmitted));
    }

    #[test]
    fn test_osr_exit() {
        let mut controller = OsrController::new();

        let entry = OsrEntry {
            func_id: fid(1),
            loop_header_block: block(5),
            induction_vars: vec![value(1)],
            live_values: BTreeSet::new(),
        };
        controller.admit_loop_entry(entry).unwrap();

        // Admit an exit point
        let exit = OsrExit {
            func_id: fid(1),
            exit_block: block(10),
            reason: ExitReason::LoopComplete,
        };
        let result = controller.admit_exit(exit);
        assert!(result.is_ok());

        // Verify exit is registered
        let exits = controller.get_exits(fid(1));
        assert_eq!(exits.len(), 1);
        assert_eq!(exits[0].reason, ExitReason::LoopComplete);
    }

    #[test]
    fn test_osr_exit_invalid_function() {
        let mut controller = OsrController::new();

        // Try to admit exit for non-admitted function
        let exit = OsrExit {
            func_id: fid(99),
            exit_block: block(10),
            reason: ExitReason::Deopt,
        };
        let result = controller.admit_exit(exit);
        assert_eq!(result, Err(OsrError::FunctionNotFound));
    }

    #[test]
    fn test_cost_evaluation() {
        let controller = OsrController::new();

        let entry = OsrEntry {
            func_id: fid(1),
            loop_header_block: block(5),
            induction_vars: vec![value(1), value(2), value(3)],
            live_values: {
                let mut set = BTreeSet::new();
                for i in 0..10 {
                    set.insert(value(i));
                }
                set
            },
        };

        let cost = controller.evaluate_cost(&entry);

        // Verify cost components are reasonable
        assert!(cost.compile_time_ms > 0.0);
        assert!(cost.code_size_bytes > 0);
        assert!(cost.metadata_bytes > 0);
        assert!(cost.expected_speedup > 1.0);

        // More induction vars = higher speedup
        let entry2 = OsrEntry {
            func_id: fid(2),
            loop_header_block: block(5),
            induction_vars: vec![value(1)],
            live_values: BTreeSet::new(),
        };
        let cost2 = controller.evaluate_cost(&entry2);
        assert!(cost.expected_speedup > cost2.expected_speedup);
    }

    #[test]
    fn test_should_osr() {
        let mut controller = OsrController::with_config(1000, 4);

        let entry = OsrEntry {
            func_id: fid(1),
            loop_header_block: block(5),
            induction_vars: vec![value(1)],
            live_values: BTreeSet::new(),
        };
        controller.admit_loop_entry(entry).unwrap();

        // Below threshold - no OSR
        assert!(!controller.should_osr(fid(1), 500));

        // Above threshold - OSR should trigger
        assert!(controller.should_osr(fid(1), 1500));

        // Non-admitted function - no OSR
        assert!(!controller.should_osr(fid(99), 10000));
    }

    #[test]
    fn test_osr_clear_function() {
        let mut controller = OsrController::new();

        let entry = OsrEntry {
            func_id: fid(1),
            loop_header_block: block(5),
            induction_vars: vec![value(1)],
            live_values: BTreeSet::new(),
        };
        controller.admit_loop_entry(entry).unwrap();

        let exit = OsrExit {
            func_id: fid(1),
            exit_block: block(10),
            reason: ExitReason::Deopt,
        };
        controller.admit_exit(exit).unwrap();

        // Clear function
        controller.clear_function(fid(1));

        // Both entry and exits should be gone
        assert!(controller.get_entry(fid(1)).is_none());
        assert!(controller.get_exits(fid(1)).is_empty());
    }

    #[test]
    fn test_explicit_exit_reasons() {
        let mut controller = OsrController::new();

        let entry = OsrEntry {
            func_id: fid(1),
            loop_header_block: block(5),
            induction_vars: vec![value(1)],
            live_values: {
                let mut set = BTreeSet::new();
                set.insert(value(1));
                set
            },
        };
        controller.admit_loop_entry(entry).unwrap();

        // Test all exit reasons
        let reasons = [
            ExitReason::LoopComplete,
            ExitReason::Exception,
            ExitReason::Deopt,
            ExitReason::Explicit,
        ];

        for (i, reason) in reasons.iter().enumerate() {
            let exit = OsrExit {
                func_id: fid(1),
                exit_block: block(10 + i as u32),
                reason: *reason,
            };
            controller.admit_exit(exit).unwrap();
        }

        let exits = controller.get_exits(fid(1));
        assert_eq!(exits.len(), 4);
    }
}