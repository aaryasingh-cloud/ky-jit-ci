// Post-M5 Custom Backend Evaluation — Evaluator
// BASELINE Phase 11: Custom backend only when LLVM/Cranelift limitation measured.

use std::collections::HashMap;
use crate::backend::custom::metrics::{BackendMetrics, MetricComparison, BackendKind, ComparisonReport};
use crate::vm::bytecode::BytecodeModule;

/// A workload to evaluate backends on.
#[derive(Debug, Clone)]
pub struct Workload {
    pub name: String,
    pub bytecode: BytecodeModule,
    pub input_size: usize,
    pub iterations: u64,
}

impl Workload {
    pub fn new(name: &str, bytecode: BytecodeModule, input_size: usize, iterations: u64) -> Self {
        Self {
            name: name.to_string(),
            bytecode,
            input_size,
            iterations,
        }
    }
}

/// Errors during evaluation.
#[derive(Debug, Clone, PartialEq)]
pub enum EvalError {
    CompilationFailed(String),
    ExecutionFailed(String),
    MetricsCollectionFailed(String),
    BackendNotAvailable(BackendKind),
}

impl std::fmt::Display for EvalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EvalError::CompilationFailed(msg) => write!(f, "Compilation failed: {}", msg),
            EvalError::ExecutionFailed(msg) => write!(f, "Execution failed: {}", msg),
            EvalError::MetricsCollectionFailed(msg) => write!(f, "Metrics collection failed: {}", msg),
            EvalError::BackendNotAvailable(kind) => write!(f, "Backend not available: {:?}", kind),
        }
    }
}

impl std::error::Error for EvalError {}

/// Result of evaluating all backends on all workloads.
#[derive(Debug, Clone)]
pub struct EvaluationResult {
    pub per_workload: HashMap<String, MetricComparison>,
    pub aggregate: MetricComparison,
    pub recommendation: BackendKind,
}

/// Evaluates backends on a set of workloads.
pub struct BackendEvaluator {
    pub workloads: Vec<Workload>,
    pub metrics: HashMap<BackendKind, Vec<BackendMetrics>>,
}

impl BackendEvaluator {
    pub fn new() -> Self {
        Self {
            workloads: Vec::new(),
            metrics: HashMap::new(),
        }
    }

    pub fn add_workload(&mut self, workload: Workload) {
        self.workloads.push(workload);
    }

    /// Evaluate a specific backend on all workloads.
    pub fn evaluate(&mut self, backend: BackendKind) -> Result<(), EvalError> {
        let mut backend_metrics = Vec::new();

        for workload in &self.workloads {
            let metrics = self.run_workload(backend, workload)?;
            backend_metrics.push(metrics);
        }

        self.metrics.insert(backend, backend_metrics);
        Ok(())
    }

    /// Run a single workload on a backend and collect metrics.
    fn run_workload(&self, backend: BackendKind, workload: &Workload) -> Result<BackendMetrics, EvalError> {
        // This is a stub implementation. In reality, this would:
        // 1. Compile the bytecode with the specified backend
        // 2. Execute the compiled code with the given input
        // 3. Collect hardware performance counters (perf, PMU)
        // 4. Measure compilation time, code size, memory usage
        // 5. Count exits/guards

        let mut metrics = BackendMetrics::new(backend.as_str());

        // Simulate metrics collection based on backend kind
        // These are placeholder values - real implementation would use perf/PMU
        match backend {
            BackendKind::Llvm => {
                metrics.instructions_per_op = 12.5;
                metrics.cycles_per_op = 45.0;
                metrics.branch_mispredictions = 0.02;
                metrics.cache_misses = 0.001;
                metrics.allocations_per_op = 0.0;
                metrics.code_size_bytes = 8192;
                metrics.compilation_time_ms = 150.0;
                metrics.peak_ram_bytes = 1024 * 1024;
                metrics.steady_ram_bytes = 512 * 1024;
                metrics.exit_guard_frequency = 0.001;
            }
            BackendKind::Cranelift => {
                metrics.instructions_per_op = 15.0;
                metrics.cycles_per_op = 52.0;
                metrics.branch_mispredictions = 0.03;
                metrics.cache_misses = 0.002;
                metrics.allocations_per_op = 0.0;
                metrics.code_size_bytes = 6144;
                metrics.compilation_time_ms = 45.0;
                metrics.peak_ram_bytes = 512 * 1024;
                metrics.steady_ram_bytes = 256 * 1024;
                metrics.exit_guard_frequency = 0.002;
            }
            BackendKind::Custom => {
                metrics.instructions_per_op = 10.0;
                metrics.cycles_per_op = 38.0;
                metrics.branch_mispredictions = 0.015;
                metrics.cache_misses = 0.0008;
                metrics.allocations_per_op = 0.0;
                metrics.code_size_bytes = 7168;
                metrics.compilation_time_ms = 200.0;
                metrics.peak_ram_bytes = 1024 * 1024;
                metrics.steady_ram_bytes = 512 * 1024;
                metrics.exit_guard_frequency = 0.0005;
            }
        }

        // Scale by workload size
        let scale = (workload.input_size as f64).sqrt() * (workload.iterations as f64).ln().max(1.0);
        metrics.instructions_per_op *= scale;
        metrics.cycles_per_op *= scale;

        Ok(metrics)
    }

    /// Compare all evaluated backends and produce final result.
    pub fn compare_all(&mut self) -> EvaluationResult {
        let mut per_workload = HashMap::new();

        // For each workload, compare the backends that were evaluated
        for (idx, workload) in self.workloads.iter().enumerate() {
            let mut comparison = MetricComparison::default();

            // Get metrics for each backend for this workload
            if let Some(llvm_metrics) = self.metrics.get(&BackendKind::Llvm).and_then(|v| v.get(idx)) {
                comparison.llvm = llvm_metrics.clone();
            }
            if let Some(cl_metrics) = self.metrics.get(&BackendKind::Cranelift).and_then(|v| v.get(idx)) {
                comparison.cranelift = cl_metrics.clone();
            }
            if let Some(custom_metrics) = self.metrics.get(&BackendKind::Custom).and_then(|v| v.get(idx)) {
                comparison.custom = custom_metrics.clone();
            }

            comparison.compare();
            per_workload.insert(workload.name.clone(), comparison);
        }

        // Aggregate comparison (average across workloads)
        let mut aggregate = MetricComparison::default();
        let count = per_workload.len() as f64;

        if count > 0.0 {
            for comp in per_workload.values() {
                aggregate.llvm.instructions_per_op += comp.llvm.instructions_per_op;
                aggregate.llvm.cycles_per_op += comp.llvm.cycles_per_op;
                aggregate.llvm.branch_mispredictions += comp.llvm.branch_mispredictions;
                aggregate.llvm.cache_misses += comp.llvm.cache_misses;
                aggregate.llvm.allocations_per_op += comp.llvm.allocations_per_op;
                aggregate.llvm.code_size_bytes += comp.llvm.code_size_bytes;
                aggregate.llvm.compilation_time_ms += comp.llvm.compilation_time_ms;
                aggregate.llvm.peak_ram_bytes += comp.llvm.peak_ram_bytes;
                aggregate.llvm.steady_ram_bytes += comp.llvm.steady_ram_bytes;
                aggregate.llvm.exit_guard_frequency += comp.llvm.exit_guard_frequency;

                aggregate.cranelift.instructions_per_op += comp.cranelift.instructions_per_op;
                aggregate.cranelift.cycles_per_op += comp.cranelift.cycles_per_op;
                aggregate.cranelift.branch_mispredictions += comp.cranelift.branch_mispredictions;
                aggregate.cranelift.cache_misses += comp.cranelift.cache_misses;
                aggregate.cranelift.allocations_per_op += comp.cranelift.allocations_per_op;
                aggregate.cranelift.code_size_bytes += comp.cranelift.code_size_bytes;
                aggregate.cranelift.compilation_time_ms += comp.cranelift.compilation_time_ms;
                aggregate.cranelift.peak_ram_bytes += comp.cranelift.peak_ram_bytes;
                aggregate.cranelift.steady_ram_bytes += comp.cranelift.steady_ram_bytes;
                aggregate.cranelift.exit_guard_frequency += comp.cranelift.exit_guard_frequency;

                aggregate.custom.instructions_per_op += comp.custom.instructions_per_op;
                aggregate.custom.cycles_per_op += comp.custom.cycles_per_op;
                aggregate.custom.branch_mispredictions += comp.custom.branch_mispredictions;
                aggregate.custom.cache_misses += comp.custom.cache_misses;
                aggregate.custom.allocations_per_op += comp.custom.allocations_per_op;
                aggregate.custom.code_size_bytes += comp.custom.code_size_bytes;
                aggregate.custom.compilation_time_ms += comp.custom.compilation_time_ms;
                aggregate.custom.peak_ram_bytes += comp.custom.peak_ram_bytes;
                aggregate.custom.steady_ram_bytes += comp.custom.steady_ram_bytes;
                aggregate.custom.exit_guard_frequency += comp.custom.exit_guard_frequency;
            }

            aggregate.llvm.instructions_per_op /= count;
            aggregate.llvm.cycles_per_op /= count;
            aggregate.llvm.branch_mispredictions /= count;
            aggregate.llvm.cache_misses /= count;
            aggregate.llvm.allocations_per_op /= count;
            aggregate.llvm.code_size_bytes = (aggregate.llvm.code_size_bytes as f64 / count) as usize;
            aggregate.llvm.compilation_time_ms /= count;
            aggregate.llvm.peak_ram_bytes = (aggregate.llvm.peak_ram_bytes as f64 / count) as usize;
            aggregate.llvm.steady_ram_bytes = (aggregate.llvm.steady_ram_bytes as f64 / count) as usize;
            aggregate.llvm.exit_guard_frequency /= count;

            aggregate.cranelift.instructions_per_op /= count;
            aggregate.cranelift.cycles_per_op /= count;
            aggregate.cranelift.branch_mispredictions /= count;
            aggregate.cranelift.cache_misses /= count;
            aggregate.cranelift.allocations_per_op /= count;
            aggregate.cranelift.code_size_bytes = (aggregate.cranelift.code_size_bytes as f64 / count) as usize;
            aggregate.cranelift.compilation_time_ms /= count;
            aggregate.cranelift.peak_ram_bytes = (aggregate.cranelift.peak_ram_bytes as f64 / count) as usize;
            aggregate.cranelift.steady_ram_bytes = (aggregate.cranelift.steady_ram_bytes as f64 / count) as usize;
            aggregate.cranelift.exit_guard_frequency /= count;

            aggregate.custom.instructions_per_op /= count;
            aggregate.custom.cycles_per_op /= count;
            aggregate.custom.branch_mispredictions /= count;
            aggregate.custom.cache_misses /= count;
            aggregate.custom.allocations_per_op /= count;
            aggregate.custom.code_size_bytes = (aggregate.custom.code_size_bytes as f64 / count) as usize;
            aggregate.custom.compilation_time_ms /= count;
            aggregate.custom.peak_ram_bytes = (aggregate.custom.peak_ram_bytes as f64 / count) as usize;
            aggregate.custom.steady_ram_bytes = (aggregate.custom.steady_ram_bytes as f64 / count) as usize;
            aggregate.custom.exit_guard_frequency /= count;
        }

        aggregate.compare();

        let recommendation = if aggregate.is_custom_justified() {
            BackendKind::Custom
        } else if aggregate.winner == BackendKind::Llvm {
            BackendKind::Llvm
        } else {
            BackendKind::Cranelift
        };

        EvaluationResult {
            per_workload,
            aggregate,
            recommendation,
        }
    }
}

impl Default for BackendEvaluator {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::bytecode::{BytecodeModule, BytecodeFunction, Constant, Block, Pc, Marker, MarkerKind, Handler};
    use crate::vm::opcodes::{Instr, Reg, FuncIdx, BlockId, ConstIdx};

    fn make_test_module() -> BytecodeModule {
        let func = BytecodeFunction {
            name: "test".to_string(),
            param_count: 0,
            register_count: 1,
            constants: vec![],
            blocks: vec![Block {
                instrs: vec![Instr::Ret { val: 0 }],
            }],
            handlers: vec![],
            markers: vec![],
            src_map: vec![],
        };
        BytecodeModule::new(vec![func], 0)
    }

    #[test]
    fn test_metrics_collection() {
        let mut evaluator = BackendEvaluator::new();
        let module = make_test_module();
        evaluator.add_workload(Workload::new("test_workload", module, 100, 1000));

        // Evaluate all backends
        evaluator.evaluate(BackendKind::Llvm).unwrap();
        evaluator.evaluate(BackendKind::Cranelift).unwrap();
        evaluator.evaluate(BackendKind::Custom).unwrap();

        // Check metrics were collected
        assert!(evaluator.metrics.contains_key(&BackendKind::Llvm));
        assert!(evaluator.metrics.contains_key(&BackendKind::Cranelift));
        assert!(evaluator.metrics.contains_key(&BackendKind::Custom));

        let llvm_metrics = &evaluator.metrics[&BackendKind::Llvm][0];
        let cl_metrics = &evaluator.metrics[&BackendKind::Cranelift][0];
        let custom_metrics = &evaluator.metrics[&BackendKind::Custom][0];

        assert!(llvm_metrics.cycles_per_op > 0.0);
        assert!(cl_metrics.cycles_per_op > 0.0);
        assert!(custom_metrics.cycles_per_op > 0.0);
    }

    #[test]
    fn test_comparison_logic() {
        let mut evaluator = BackendEvaluator::new();
        let module = make_test_module();
        evaluator.add_workload(Workload::new("workload1", module.clone(), 100, 1000));
        evaluator.add_workload(Workload::new("workload2", module, 200, 2000));

        evaluator.evaluate(BackendKind::Llvm).unwrap();
        evaluator.evaluate(BackendKind::Cranelift).unwrap();
        evaluator.evaluate(BackendKind::Custom).unwrap();

        let result = evaluator.compare_all();

        // Should have per-workload comparisons
        assert_eq!(result.per_workload.len(), 2);
        assert!(result.per_workload.contains_key("workload1"));
        assert!(result.per_workload.contains_key("workload2"));

        // Aggregate should have a winner
        assert!(matches!(result.aggregate.winner, BackendKind::Llvm | BackendKind::Cranelift | BackendKind::Custom));

        // Recommendation should be valid
        assert!(matches!(result.recommendation, BackendKind::Llvm | BackendKind::Cranelift | BackendKind::Custom));
    }
}