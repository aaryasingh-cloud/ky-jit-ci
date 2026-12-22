// Post-M5 Custom Backend Evaluation — Decision Logic
// BASELINE Phase 11: Custom backend only when LLVM/Cranelift limitation measured.

use crate::backend::custom::eval::EvaluationResult;
use crate::backend::custom::metrics::BackendKind;

/// Criteria for adopting a custom backend.
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionCriteria {
    /// Minimum speedup vs LLVM on cycles_per_op (e.g., 0.10 = 10% faster)
    pub min_speedup_vs_llvm: f64,
    /// Maximum code size increase vs LLVM (e.g., 0.20 = 20% larger max)
    pub max_code_size_increase: f64,
    /// Maximum compilation time increase vs LLVM (e.g., 2.0 = 2x slower max)
    pub max_compilation_time_increase: f64,
    /// Minimum workload coverage where custom must win (e.g., 0.60 = 60% of workloads)
    pub min_workload_coverage: f64,
}

impl Default for DecisionCriteria {
    fn default() -> Self {
        Self {
            min_speedup_vs_llvm: 0.10,
            max_code_size_increase: 0.20,
            max_compilation_time_increase: 2.0,
            min_workload_coverage: 0.60,
        }
    }
}

/// Final decision on which backend to use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    KeepLlvm,
    KeepCranelift,
    AdoptCustom,
    Hybrid,
}

/// Decision engine for backend selection.
#[derive(Debug, Clone)]
pub struct BackendDecision {
    pub criteria: DecisionCriteria,
    pub result: Option<EvaluationResult>,
    pub decision: Decision,
}

impl BackendDecision {
    pub fn new(criteria: DecisionCriteria) -> Self {
        Self {
            criteria,
            result: None,
            decision: Decision::KeepLlvm,
        }
    }

    /// Evaluate the result and make a decision.
    pub fn evaluate(&mut self, result: EvaluationResult) -> Decision {
        self.result = Some(result.clone());
        self.decision = self.make_decision(&result);
        self.decision
    }

    fn make_decision(&self, result: &EvaluationResult) -> Decision {
        let aggregate = &result.aggregate;

        // Check if custom is justified per aggregate metrics
        let custom_justified = aggregate.is_custom_justified();

        // Check workload coverage
        let total_workloads = result.per_workload.len();
        let custom_wins = result.per_workload.values()
            .filter(|c| c.winner == BackendKind::Custom)
            .count();
        let coverage = if total_workloads > 0 {
            custom_wins as f64 / total_workloads as f64
        } else {
            0.0
        };

        // Get key margins
        let cycles_margin = aggregate.margins.get("cycles_per_op").copied().unwrap_or(0.0);
        let code_size_margin = aggregate.margins.get("code_size_bytes").copied().unwrap_or(0.0);
        let compile_time_margin = aggregate.margins.get("compilation_time_ms").copied().unwrap_or(0.0);

        // Custom must meet ALL criteria
        let meets_speedup = cycles_margin >= self.criteria.min_speedup_vs_llvm;
        let meets_code_size = code_size_margin >= -self.criteria.max_code_size_increase; // negative = custom larger
        let meets_compile_time = compile_time_margin >= -self.criteria.max_compilation_time_increase * aggregate.llvm.compilation_time_ms / 100.0;
        let meets_coverage = coverage >= self.criteria.min_workload_coverage;

        if custom_justified && meets_speedup && meets_code_size && meets_compile_time && meets_coverage {
            Decision::AdoptCustom
        } else if coverage > 0.0 && coverage < self.criteria.min_workload_coverage {
            // Custom wins on some but not enough workloads - hybrid
            Decision::Hybrid
        } else if aggregate.winner == BackendKind::Cranelift {
            Decision::KeepCranelift
        } else {
            Decision::KeepLlvm
        }
    }

    /// Generate a human-readable justification for the decision.
    pub fn justify(&self) -> String {
        let mut out = String::new();
        out.push_str("=== Backend Decision Justification ===\n");
        out.push_str(&format!("Decision: {:?}\n\n", self.decision));

        if let Some(result) = &self.result {
            let agg = &result.aggregate;
            out.push_str(&format!("Aggregate Winner: {:?}\n", agg.winner));
            out.push_str(&format!("Custom Justified: {}\n\n", agg.is_custom_justified()));

            let cycles_margin = agg.margins.get("cycles_per_op").copied().unwrap_or(0.0);
            let code_size_margin = agg.margins.get("code_size_bytes").copied().unwrap_or(0.0);
            let compile_time_margin = agg.margins.get("compilation_time_ms").copied().unwrap_or(0.0);

            out.push_str(&format!("Cycles/op margin vs LLVM: {:.1}% (required: {:.1}%)\n",
                cycles_margin * 100.0, self.criteria.min_speedup_vs_llvm * 100.0));
            out.push_str(&format!("Code size margin vs LLVM: {:.1}% (max increase: {:.1}%)\n",
                code_size_margin * 100.0, self.criteria.max_code_size_increase * 100.0));
            out.push_str(&format!("Compile time margin vs LLVM: {:.1}% (max increase: {:.1}x)\n",
                compile_time_margin * 100.0, self.criteria.max_compilation_time_increase));

            let total = result.per_workload.len();
            let custom_wins = result.per_workload.values()
                .filter(|c| c.winner == BackendKind::Custom)
                .count();
            let coverage = if total > 0 { custom_wins as f64 / total as f64 } else { 0.0 };
            out.push_str(&format!("Workload coverage: {}/{} ({:.0}%) (required: {:.0}%)\n",
                custom_wins, total, coverage * 100.0, self.criteria.min_workload_coverage * 100.0));

            out.push_str("\nPer-workload results:\n");
            for (name, comp) in &result.per_workload {
                out.push_str(&format!("  {}: winner={:?}\n", name, comp.winner));
            }
        }

        out.push_str("\nCriteria:\n");
        out.push_str(&format!("  min_speedup_vs_llvm: {:.0}%\n", self.criteria.min_speedup_vs_llvm * 100.0));
        out.push_str(&format!("  max_code_size_increase: {:.0}%\n", self.criteria.max_code_size_increase * 100.0));
        out.push_str(&format!("  max_compilation_time_increase: {:.1}x\n", self.criteria.max_compilation_time_increase));
        out.push_str(&format!("  min_workload_coverage: {:.0}%\n", self.criteria.min_workload_coverage * 100.0));

        out
    }
}

impl Default for BackendDecision {
    fn default() -> Self {
        Self::new(DecisionCriteria::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::custom::eval::EvaluationResult;
    use crate::backend::custom::metrics::{MetricComparison, BackendMetrics, BackendKind};
    use std::collections::HashMap;

    fn make_test_result(custom_wins: usize, total_workloads: usize) -> EvaluationResult {
        let mut per_workload = HashMap::new();
        for i in 0..total_workloads {
            let mut comp = MetricComparison::default();
            comp.llvm.cycles_per_op = 40.0;
            comp.llvm.code_size_bytes = 8000;
            comp.llvm.compilation_time_ms = 100.0;
            comp.llvm.branch_mispredictions = 0.01;
            comp.llvm.cache_misses = 0.001;
            comp.llvm.allocations_per_op = 0.0;
            comp.llvm.peak_ram_bytes = 1024 * 1024;
            comp.llvm.steady_ram_bytes = 512 * 1024;
            comp.llvm.exit_guard_frequency = 0.001;
            comp.llvm.instructions_per_op = 10.0;

            comp.cranelift.cycles_per_op = 45.0;
            comp.cranelift.code_size_bytes = 6000;
            comp.cranelift.compilation_time_ms = 50.0;
            comp.cranelift.branch_mispredictions = 0.02;
            comp.cranelift.cache_misses = 0.002;
            comp.cranelift.allocations_per_op = 0.0;
            comp.cranelift.peak_ram_bytes = 512 * 1024;
            comp.cranelift.steady_ram_bytes = 256 * 1024;
            comp.cranelift.exit_guard_frequency = 0.002;
            comp.cranelift.instructions_per_op = 12.0;

            comp.custom.cycles_per_op = if i < custom_wins { 35.0 } else { 50.0 };
            comp.custom.code_size_bytes = if i < custom_wins { 7000 } else { 9000 };
            comp.custom.compilation_time_ms = if i < custom_wins { 150.0 } else { 200.0 };
            comp.custom.branch_mispredictions = if i < custom_wins { 0.005 } else { 0.03 };
            comp.custom.cache_misses = if i < custom_wins { 0.0005 } else { 0.003 };
            comp.custom.allocations_per_op = 0.0;
            comp.custom.peak_ram_bytes = if i < custom_wins { 512 * 1024 } else { 1024 * 1024 };
            comp.custom.steady_ram_bytes = if i < custom_wins { 256 * 1024 } else { 512 * 1024 };
            comp.custom.exit_guard_frequency = if i < custom_wins { 0.0005 } else { 0.003 };
            comp.custom.instructions_per_op = if i < custom_wins { 8.0 } else { 15.0 };
            comp.compare();
            per_workload.insert(format!("workload{}", i), comp);
        }

        let mut aggregate = MetricComparison::default();
        aggregate.llvm.cycles_per_op = 40.0;
        aggregate.llvm.code_size_bytes = 8000;
        aggregate.llvm.compilation_time_ms = 100.0;
        aggregate.llvm.branch_mispredictions = 0.01;
        aggregate.llvm.cache_misses = 0.001;
        aggregate.llvm.allocations_per_op = 0.0;
        aggregate.llvm.peak_ram_bytes = 1024 * 1024;
        aggregate.llvm.steady_ram_bytes = 512 * 1024;
        aggregate.llvm.exit_guard_frequency = 0.001;
        aggregate.llvm.instructions_per_op = 10.0;

        aggregate.cranelift.cycles_per_op = 45.0;
        aggregate.cranelift.code_size_bytes = 6000;
        aggregate.cranelift.compilation_time_ms = 50.0;
        aggregate.cranelift.branch_mispredictions = 0.02;
        aggregate.cranelift.cache_misses = 0.002;
        aggregate.cranelift.allocations_per_op = 0.0;
        aggregate.cranelift.peak_ram_bytes = 512 * 1024;
        aggregate.cranelift.steady_ram_bytes = 256 * 1024;
        aggregate.cranelift.exit_guard_frequency = 0.002;
        aggregate.cranelift.instructions_per_op = 12.0;

        aggregate.custom.cycles_per_op = 35.0;
        aggregate.custom.code_size_bytes = 7000;
        aggregate.custom.compilation_time_ms = 150.0;
        aggregate.custom.branch_mispredictions = 0.005;
        aggregate.custom.cache_misses = 0.0005;
        aggregate.custom.allocations_per_op = 0.0;
        aggregate.custom.peak_ram_bytes = 512 * 1024;
        aggregate.custom.steady_ram_bytes = 256 * 1024;
        aggregate.custom.exit_guard_frequency = 0.0005;
        aggregate.custom.instructions_per_op = 8.0;
        aggregate.compare();

        let recommendation = if aggregate.is_custom_justified() {
            BackendKind::Custom
        } else {
            BackendKind::Llvm
        };

        EvaluationResult {
            per_workload,
            aggregate,
            recommendation,
        }
    }

    #[test]
    fn test_decision_criteria() {
        let criteria = DecisionCriteria::default();
        let mut decision = BackendDecision::new(criteria);

        // Custom wins on all workloads and meets criteria
        let result = make_test_result(3, 3);
        let d = decision.evaluate(result);
        assert_eq!(d, Decision::AdoptCustom);
    }

    #[test]
    fn test_custom_justification() {
        let criteria = DecisionCriteria {
            min_speedup_vs_llvm: 0.10,
            max_code_size_increase: 0.20,
            max_compilation_time_increase: 2.0,
            min_workload_coverage: 0.60,
        };
        let mut decision = BackendDecision::new(criteria);

        // Custom wins on all workloads
        let result = make_test_result(3, 3);
        let d = decision.evaluate(result);
        assert_eq!(d, Decision::AdoptCustom);

        // Verify justification contains expected info
        let justification = decision.justify();
        assert!(justification.contains("AdoptCustom"));
        assert!(justification.contains("min_speedup_vs_llvm"));
    }

    #[test]
    fn test_hybrid_decision() {
        let criteria = DecisionCriteria {
            min_speedup_vs_llvm: 0.10,
            max_code_size_increase: 0.20,
            max_compilation_time_increase: 2.0,
            min_workload_coverage: 0.60,
        };
        let mut decision = BackendDecision::new(criteria);

        // Custom wins on 2 of 5 workloads (40% coverage < 60% required)
        let result = make_test_result(2, 5);
        let d = decision.evaluate(result);
        assert_eq!(d, Decision::Hybrid);
    }

    #[test]
    fn test_keep_llvm_decision() {
        let criteria = DecisionCriteria::default();
        let mut decision = BackendDecision::new(criteria);

        // Custom doesn't win on any workload
        let result = make_test_result(0, 3);
        let d = decision.evaluate(result);
        assert_eq!(d, Decision::KeepLlvm);
    }
}