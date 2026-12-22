// Post-M5 Custom Backend Evaluation (BASELINE Phase 11)
// Custom backend only when LLVM/Cranelift limitation measured.

pub mod eval;
pub mod metrics;
pub mod decision;

pub use eval::{BackendEvaluator, EvaluationResult, Workload, EvalError};
pub use metrics::{BackendMetrics, MetricComparison, BackendKind, ComparisonReport};
pub use decision::{BackendDecision, DecisionCriteria, Decision};