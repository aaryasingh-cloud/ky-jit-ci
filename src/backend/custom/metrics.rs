// Post-M5 Custom Backend Evaluation — Metrics Collection
// BASELINE Phase 11: Custom backend only when LLVM/Cranelift limitation measured.

use std::collections::HashMap;

/// Metrics collected for a single backend on a workload.
#[derive(Debug, Clone, PartialEq)]
pub struct BackendMetrics {
    pub name: String,
    pub instructions_per_op: f64,
    pub cycles_per_op: f64,
    pub branch_mispredictions: f64,
    pub cache_misses: f64,
    pub allocations_per_op: f64,
    pub code_size_bytes: usize,
    pub compilation_time_ms: f64,
    pub peak_ram_bytes: usize,
    pub steady_ram_bytes: usize,
    pub exit_guard_frequency: f64,
}

impl BackendMetrics {
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            instructions_per_op: 0.0,
            cycles_per_op: 0.0,
            branch_mispredictions: 0.0,
            cache_misses: 0.0,
            allocations_per_op: 0.0,
            code_size_bytes: 0,
            compilation_time_ms: 0.0,
            peak_ram_bytes: 0,
            steady_ram_bytes: 0,
            exit_guard_frequency: 0.0,
        }
    }
}

/// Backend kind for comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendKind {
    Llvm,
    Cranelift,
    Custom,
}

impl BackendKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            BackendKind::Llvm => "llvm",
            BackendKind::Cranelift => "cranelift",
            BackendKind::Custom => "custom",
        }
    }
}

/// Comparison report for a single metric.
#[derive(Debug, Clone, PartialEq)]
pub struct ComparisonReport {
    pub metric: String,
    pub llvm_value: f64,
    pub cranelift_value: f64,
    pub custom_value: f64,
    pub winner: BackendKind,
    pub margin_vs_llvm: f64,
    pub margin_vs_cranelift: f64,
}

/// Aggregated comparison across all metrics.
#[derive(Debug, Clone, PartialEq)]
pub struct MetricComparison {
    pub llvm: BackendMetrics,
    pub cranelift: BackendMetrics,
    pub custom: BackendMetrics,
    pub winner: BackendKind,
    pub margins: HashMap<String, f64>,
    pub per_metric: Vec<ComparisonReport>,
}

impl MetricComparison {
    /// Compare all metrics and determine the winner.
    pub fn compare(&mut self) -> BackendKind {
        let mut scores = HashMap::new();
        let mut total_margin = 0.0;
        let mut metric_count = 0;

        // Metrics where lower is better
        let lower_is_better = [
            ("instructions_per_op", self.llvm.instructions_per_op, self.cranelift.instructions_per_op, self.custom.instructions_per_op),
            ("cycles_per_op", self.llvm.cycles_per_op, self.cranelift.cycles_per_op, self.custom.cycles_per_op),
            ("branch_mispredictions", self.llvm.branch_mispredictions, self.cranelift.branch_mispredictions, self.custom.branch_mispredictions),
            ("cache_misses", self.llvm.cache_misses, self.cranelift.cache_misses, self.custom.cache_misses),
            ("allocations_per_op", self.llvm.allocations_per_op, self.cranelift.allocations_per_op, self.custom.allocations_per_op),
            ("code_size_bytes", self.llvm.code_size_bytes as f64, self.cranelift.code_size_bytes as f64, self.custom.code_size_bytes as f64),
            ("compilation_time_ms", self.llvm.compilation_time_ms, self.cranelift.compilation_time_ms, self.custom.compilation_time_ms),
            ("peak_ram_bytes", self.llvm.peak_ram_bytes as f64, self.cranelift.peak_ram_bytes as f64, self.custom.peak_ram_bytes as f64),
            ("steady_ram_bytes", self.llvm.steady_ram_bytes as f64, self.cranelift.steady_ram_bytes as f64, self.custom.steady_ram_bytes as f64),
            ("exit_guard_frequency", self.llvm.exit_guard_frequency, self.cranelift.exit_guard_frequency, self.custom.exit_guard_frequency),
        ];

        self.per_metric.clear();

        for (name, llvm_val, cranelift_val, custom_val) in lower_is_better {
            let winner = if custom_val <= llvm_val && custom_val <= cranelift_val {
                BackendKind::Custom
            } else if llvm_val <= cranelift_val {
                BackendKind::Llvm
            } else {
                BackendKind::Cranelift
            };

            let margin_vs_llvm = if llvm_val != 0.0 { (llvm_val - custom_val) / llvm_val } else { 0.0 };
            let margin_vs_cranelift = if cranelift_val != 0.0 { (cranelift_val - custom_val) / cranelift_val } else { 0.0 };

            self.per_metric.push(ComparisonReport {
                metric: name.to_string(),
                llvm_value: llvm_val,
                cranelift_value: cranelift_val,
                custom_value: custom_val,
                winner,
                margin_vs_llvm,
                margin_vs_cranelift,
            });

            self.margins.insert(name.to_string(), margin_vs_llvm);

            // Score: +1 for each metric custom wins, weighted by margin
            if winner == BackendKind::Custom {
                *scores.entry(BackendKind::Custom).or_insert(0.0) += 1.0 + margin_vs_llvm.max(0.0);
            } else if winner == BackendKind::Llvm {
                *scores.entry(BackendKind::Llvm).or_insert(0.0) += 1.0;
            } else {
                *scores.entry(BackendKind::Cranelift).or_insert(0.0) += 1.0;
            }

            total_margin += margin_vs_llvm;
            metric_count += 1;
        }

        // Determine overall winner
        self.winner = *scores.iter().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|(k, _)| k).unwrap_or(&BackendKind::Llvm);

        self.winner
    }

    /// Check if custom backend is justified (beats LLVM on key metrics).
    pub fn is_custom_justified(&self) -> bool {
        // Custom must beat LLVM on at least cycles_per_op AND code_size_bytes
        // with at least 10% margin on cycles_per_op
        let cycles_margin = self.margins.get("cycles_per_op").copied().unwrap_or(0.0);
        let code_size_margin = self.margins.get("code_size_bytes").copied().unwrap_or(0.0);

        self.winner == BackendKind::Custom
            && cycles_margin > 0.10
            && code_size_margin > 0.0
    }

    /// Generate a human-readable report.
    pub fn report(&self) -> String {
        let mut out = String::new();
        out.push_str("=== Backend Metric Comparison ===\n");
        out.push_str(&format!("Overall Winner: {:?}\n", self.winner));
        out.push_str(&format!("Custom Justified: {}\n\n", self.is_custom_justified()));

        for m in &self.per_metric {
            out.push_str(&format!(
                "{:30} | LLVM: {:>10.3} | CL: {:>10.3} | Custom: {:>10.3} | Winner: {:?} | vs LLVM: {:>+6.1}% | vs CL: {:>+6.1}%\n",
                m.metric,
                m.llvm_value,
                m.cranelift_value,
                m.custom_value,
                m.winner,
                m.margin_vs_llvm * 100.0,
                m.margin_vs_cranelift * 100.0
            ));
        }

        out
    }
}

impl Default for MetricComparison {
    fn default() -> Self {
        Self {
            llvm: BackendMetrics::new("llvm"),
            cranelift: BackendMetrics::new("cranelift"),
            custom: BackendMetrics::new("custom"),
            winner: BackendKind::Llvm,
            margins: HashMap::new(),
            per_metric: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_metrics_collection() {
        let mut llvm = BackendMetrics::new("llvm");
        llvm.instructions_per_op = 10.0;
        llvm.cycles_per_op = 40.0;
        llvm.code_size_bytes = 8000;
        llvm.compilation_time_ms = 100.0;

        let mut cranelift = BackendMetrics::new("cranelift");
        cranelift.instructions_per_op = 12.0;
        cranelift.cycles_per_op = 45.0;
        cranelift.code_size_bytes = 6000;
        cranelift.compilation_time_ms = 50.0;

        let mut custom = BackendMetrics::new("custom");
        custom.instructions_per_op = 8.0;
        custom.cycles_per_op = 35.0;
        custom.code_size_bytes = 7000;
        custom.compilation_time_ms = 150.0;

        let mut comparison = MetricComparison {
            llvm: llvm.clone(),
            cranelift: cranelift.clone(),
            custom: custom.clone(),
            ..Default::default()
        };

        let winner = comparison.compare();
        assert_eq!(winner, BackendKind::Custom);
        assert!(comparison.margins.contains_key("instructions_per_op"));
        assert!(comparison.margins.contains_key("cycles_per_op"));
        assert!(comparison.margins.contains_key("code_size_bytes"));
    }

    #[test]
    fn test_comparison_logic() {
        // LLVM wins - set all metrics so defaults don't interfere
        let mut comparison = MetricComparison {
            llvm: BackendMetrics::new("llvm"),
            cranelift: BackendMetrics::new("cranelift"),
            custom: BackendMetrics::new("custom"),
            ..Default::default()
        };
        comparison.llvm.cycles_per_op = 30.0;
        comparison.llvm.instructions_per_op = 10.0;
        comparison.llvm.code_size_bytes = 5000;
        comparison.llvm.branch_mispredictions = 0.01;
        comparison.llvm.cache_misses = 0.001;
        comparison.llvm.allocations_per_op = 0.0;
        comparison.llvm.compilation_time_ms = 100.0;
        comparison.llvm.peak_ram_bytes = 1024 * 1024;
        comparison.llvm.steady_ram_bytes = 512 * 1024;
        comparison.llvm.exit_guard_frequency = 0.001;

        comparison.cranelift.cycles_per_op = 40.0;
        comparison.cranelift.instructions_per_op = 12.0;
        comparison.cranelift.code_size_bytes = 6000;
        comparison.cranelift.branch_mispredictions = 0.02;
        comparison.cranelift.cache_misses = 0.002;
        comparison.cranelift.allocations_per_op = 0.0;
        comparison.cranelift.compilation_time_ms = 50.0;
        comparison.cranelift.peak_ram_bytes = 512 * 1024;
        comparison.cranelift.steady_ram_bytes = 256 * 1024;
        comparison.cranelift.exit_guard_frequency = 0.002;

        comparison.custom.cycles_per_op = 50.0;
        comparison.custom.instructions_per_op = 15.0;
        comparison.custom.code_size_bytes = 7000;
        comparison.custom.branch_mispredictions = 0.03;
        comparison.custom.cache_misses = 0.003;
        comparison.custom.allocations_per_op = 0.0;
        comparison.custom.compilation_time_ms = 150.0;
        comparison.custom.peak_ram_bytes = 1024 * 1024;
        comparison.custom.steady_ram_bytes = 512 * 1024;
        comparison.custom.exit_guard_frequency = 0.003;

        let winner = comparison.compare();
        assert_eq!(winner, BackendKind::Llvm);

        // Custom wins
        comparison.custom.cycles_per_op = 25.0;
        comparison.custom.instructions_per_op = 8.0;
        comparison.custom.code_size_bytes = 4500;
        comparison.custom.branch_mispredictions = 0.005;
        comparison.custom.cache_misses = 0.0005;
        comparison.custom.compilation_time_ms = 80.0;
        comparison.custom.peak_ram_bytes = 512 * 1024;
        comparison.custom.steady_ram_bytes = 256 * 1024;
        comparison.custom.exit_guard_frequency = 0.0005;
        let winner = comparison.compare();
        assert_eq!(winner, BackendKind::Custom);
    }

    #[test]
    fn test_custom_justification() {
        let mut comparison = MetricComparison {
            llvm: BackendMetrics::new("llvm"),
            cranelift: BackendMetrics::new("cranelift"),
            custom: BackendMetrics::new("custom"),
            ..Default::default()
        };
        // Custom beats LLVM by >10% on cycles and code size
        comparison.llvm.cycles_per_op = 40.0;
        comparison.custom.cycles_per_op = 35.0; // 12.5% better
        comparison.llvm.code_size_bytes = 8000;
        comparison.custom.code_size_bytes = 7000; // 12.5% better
        comparison.llvm.instructions_per_op = 10.0;
        comparison.custom.instructions_per_op = 9.0;

        comparison.compare();
        assert!(comparison.is_custom_justified());

        // Not justified if only beats on one metric
        comparison.custom.code_size_bytes = 9000; // worse code size
        comparison.compare();
        assert!(!comparison.is_custom_justified());
    }
}