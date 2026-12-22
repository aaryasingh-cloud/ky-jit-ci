//! SPP Layer 2 — Runtime Measurement Loop (Phase 3b)
//!
//! Runtime decision tree: cold → serial, warm → analytic model, hot → autotune + cache.
//! Reuses the harness's measurement protocol at runtime for continuous optimization.

use crate::layer2::emit::{emit_candidates, loop_ir_from_analysis, CompiledKernel, TransformCandidate, TransformKind, TransformParams};
use crate::layer2::autotuner::{Autotuner, AutotunerConfig, AutotuneResult, ConfigResult, WorkingSetSize, BestConfig};
use crate::layer1::types::{DependenceAnalysis, LoopKind};
use crate::HardwareModel;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use serde::{Deserialize, Serialize};

/// Runtime profiling state for a loop
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoopProfile {
    /// Loop hash from analysis
    pub loop_hash: String,
    /// Number of times this loop has been executed
    pub execution_count: u64,
    /// Cumulative execution time (cycles)
    pub total_cycles: u64,
    /// Current best configuration found
    pub best_config: Option<RuntimeConfig>,
    /// Whether this loop is hot enough for autotuning
    pub is_hot: bool,
    /// Kernel identity recorded at measurement time (e.g. "copy"). Threaded
    /// through so the Warm/Hot paths can emit real candidates instead of
    /// guessing an "unknown" kernel name.
    #[serde(default)]
    pub kernel_name: Option<String>,
}

/// Runtime configuration for a loop
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeConfig {
    pub transform_kind: String,
    pub tile_size: usize,
    pub simd_width: usize,
    pub thread_count: usize,
    pub predicted_log2_speedup: f64,
    pub measured_speedup: f64,
}

/// Decision tree result for a loop
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RuntimeDecision {
    /// Loop is cold - run serial version
    Cold,
    /// Loop is warm - use analytic cost model
    Warm,
    /// Loop is hot - run autotuner and cache result
    Hot,
}

/// Runtime measurement result
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeasurementResult {
    pub config: String,  // Configuration identifier
    pub cycles: u64,
    pub valid: bool,
    pub timestamp: u64,
}

/// Runtime autotuner with caching
pub struct RuntimeAutotuner {
    autotuner: Autotuner,
    /// Cache of profiles by loop hash
    profiles: Arc<Mutex<HashMap<String, LoopProfile>>>,
    /// Autotune cache by (loop_hash, hardware_fingerprint)
    autotune_cache: Arc<Mutex<HashMap<(String, String), BestConfig>>>,
    /// Measurement protocol for runtime validation
    protocol: MeasurementProtocol,
    config: RuntimeAutotunerConfig,
}

/// Runtime autotuner configuration
#[derive(Debug, Clone)]
pub struct RuntimeAutotunerConfig {
    /// Threshold for considering a loop "hot" (execution count)
    pub hot_threshold: u64,
    /// Threshold for considering a loop "warm" (execution count)
    pub warm_threshold: u64,
    /// Maximum configurations to test at runtime
    pub max_runtime_configs: usize,
    /// Minimum speedup to consider a config worthwhile
    pub min_speedup_threshold: f64,
    /// Enable runtime autotuning
    pub enabled: bool,
}

impl Default for RuntimeAutotunerConfig {
    fn default() -> Self {
        Self {
            hot_threshold: 1000,
            warm_threshold: 100,
            max_runtime_configs: 10,
            min_speedup_threshold: 1.2,
            enabled: true,
        }
    }
}

/// Measurement protocol for runtime (reuses harness protocol)
struct MeasurementProtocol {
    hw_model: crate::HardwareModel,
}

impl MeasurementProtocol {
    fn new() -> Self {
        Self {
            hw_model: crate::HardwareModel::detect_cached().clone(),
        }
    }
}

/// The four kernels the emitter can actually generate code for.
fn is_known_kernel(kernel: &str) -> bool {
    matches!(kernel, "copy" | "strided_copy" | "transpose" | "gemm")
}

/// Stable hardware fingerprint used as the autotune-cache key. Computed the
/// same way on insert and lookup so cache hits actually happen.
fn hardware_fingerprint(hw: &HardwareModel) -> String {
    format!(
        "cores_{}_smt_{}_simd_{}_l2_{}",
        hw.cpu.total_logical_cores, hw.cpu.smt, hw.simd.max_vector_width_bits, hw.cache.l2_size
    )
}

impl RuntimeAutotuner {
    pub fn new(config: RuntimeAutotunerConfig) -> Self {
        // Reduced autotuner budget for the runtime hot path: one working set
        // and a handful of configs, so re-optimization stays cheap.
        let autotuner_config = AutotunerConfig {
            max_configs_per_kernel: 8,
            timeout_secs: 60,
            working_sets: vec![WorkingSetSize::L1],
        };
        Self {
            autotuner: Autotuner::new(autotuner_config),
            profiles: Arc::new(Mutex::new(HashMap::new())),
            autotune_cache: Arc::new(Mutex::new(HashMap::new())),
            protocol: MeasurementProtocol::new(),
            config,
        }
    }

    /// Get or create profile for a loop
    fn get_or_create_profile(&self, loop_hash: &str) -> LoopProfile {
        let mut profiles = self.profiles.lock().unwrap();
        profiles.entry(loop_hash.to_string()).or_insert_with(|| LoopProfile {
            loop_hash: loop_hash.to_string(),
            execution_count: 0,
            total_cycles: 0,
            best_config: None,
            is_hot: false,
            kernel_name: None,
        }).clone()
    }

    /// Update profile after execution, recording the kernel identity.
    fn update_profile(&self, loop_hash: &str, kernel_name: &str, cycles: u64) {
        let mut profiles = self.profiles.lock().unwrap();
        let profile = profiles.entry(loop_hash.to_string()).or_insert_with(|| LoopProfile {
            loop_hash: loop_hash.to_string(),
            execution_count: 0,
            total_cycles: 0,
            best_config: None,
            is_hot: false,
            kernel_name: None,
        });
        profile.execution_count += 1;
        profile.total_cycles += cycles;
        // Update hot/cold status
        profile.is_hot = profile.execution_count >= self.config.hot_threshold;
        // Record the kernel identity (first observation wins).
        if profile.kernel_name.is_none() {
            profile.kernel_name = Some(kernel_name.to_string());
        }
    }

    /// Look up the kernel identity recorded for a loop, if any.
    fn kernel_name_for(&self, loop_hash: &str) -> Option<String> {
        let profiles = self.profiles.lock().unwrap();
        profiles.get(loop_hash).and_then(|p| p.kernel_name.clone())
    }

    /// Decision tree: cold → serial, warm → analytic model, hot → autotune + cache
    pub fn decide(&self, loop_hash: &str) -> RuntimeDecision {
        let profile = self.get_or_create_profile(loop_hash);

        if profile.execution_count < self.config.warm_threshold {
            RuntimeDecision::Cold
        } else if profile.execution_count < self.config.hot_threshold {
            RuntimeDecision::Warm
        } else {
            RuntimeDecision::Hot
        }
    }

    /// Get best configuration for current runtime state.
    ///
    /// The kernel identity is threaded from the profile (recorded at
    /// measurement time). Unknown / unrecorded kernels degrade gracefully to
    /// `None` (the caller runs the serial version) instead of panicking.
    pub fn get_config(&self, loop_hash: &str, analysis: &crate::layer1::types::DependenceAnalysis) -> Option<RuntimeConfig> {
        let decision = self.decide(loop_hash);

        match decision {
            RuntimeDecision::Cold => None, // Use serial
            RuntimeDecision::Warm => {
                // Analytic cost model on real candidates for the recorded kernel.
                let kernel = self.known_kernel_for(loop_hash)?;
                // `known_kernel_for` filters through `is_known_kernel`
                // (exactly the four emittable names), so this cannot fire.
                let loop_ir = crate::layer2::emit::loop_ir_from_analysis(analysis, &kernel)
                    .expect("known_kernel_for filtered");
                let hw = crate::HardwareModel::detect_cached().clone();
                let candidates = crate::layer2::emit::emit_candidates(&loop_ir, &hw);

                // Find best predicted config
                candidates.into_iter()
                    .filter(|c| c.code.predicted_log2_speedup > 0.0)
                    .max_by(|a, b| a.code.predicted_log2_speedup.partial_cmp(&b.code.predicted_log2_speedup).unwrap())
                    .map(|c| RuntimeConfig {
                        transform_kind: format!("{:?}", c.kind),
                        tile_size: c.code.tile_size,
                        simd_width: c.code.simd_width,
                        thread_count: c.code.thread_count,
                        predicted_log2_speedup: c.code.predicted_log2_speedup,
                        measured_speedup: 0.0,
                    })
            }
            RuntimeDecision::Hot => {
                let hw = crate::HardwareModel::detect_cached().clone();
                let hw_fingerprint = hardware_fingerprint(&hw);

                // Check cache first (keyed consistently on insert and lookup).
                {
                    let cache = self.autotune_cache.lock().unwrap();
                    if let Some(cached) = cache.get(&(loop_hash.to_string(), hw_fingerprint.clone())) {
                        return Some(RuntimeConfig {
                            transform_kind: format!("{:?}", TransformKind::Full),
                            tile_size: cached.tile_size,
                            simd_width: cached.simd_width,
                            thread_count: cached.thread_count,
                            predicted_log2_speedup: cached.speedup.log2(),
                            measured_speedup: cached.speedup,
                        });
                    }
                }

                // Need a known kernel to autotune; otherwise degrade to serial.
                let kernel = self.known_kernel_for(loop_hash)?;

                // Run the real autotuner (compiles + measures candidate C).
                let result = self.autotuner.autotune(&kernel, analysis);

                if let Some(best) = result.best_config {
                    let mut cache = self.autotune_cache.lock().unwrap();
                    cache.insert((loop_hash.to_string(), hw_fingerprint), BestConfig {
                        tile_size: best.tile_size,
                        simd_width: best.simd_width,
                        thread_count: best.thread_count,
                        speedup: best.speedup,
                        predicted_speedup: best.predicted_speedup,
                        working_set: best.working_set,
                    });

                    Some(RuntimeConfig {
                        transform_kind: "Full".into(),
                        tile_size: best.tile_size,
                        simd_width: best.simd_width,
                        thread_count: best.thread_count,
                        predicted_log2_speedup: best.speedup.log2(),
                        measured_speedup: best.speedup,
                    })
                } else {
                    None
                }
            }
        }
    }

    /// The recorded kernel name for a loop, but only if it is one of the four
    /// kernels the emitter can actually generate. `None` otherwise (graceful).
    fn known_kernel_for(&self, loop_hash: &str) -> Option<String> {
        self.kernel_name_for(loop_hash)
            .filter(|k| is_known_kernel(k))
    }

    /// Record a measurement result, threading the kernel identity through.
    pub fn record_measurement(&self, loop_hash: &str, kernel_name: &str, result: MeasurementResult) {
        self.update_profile(loop_hash, kernel_name, result.cycles);

        // If we got a significant speedup, consider updating best config
        if result.valid && result.cycles > 0 {
            let mut profiles = self.profiles.lock().unwrap();
            if let Some(profile) = profiles.get_mut(loop_hash) {
                if profile.best_config.is_none() || profile.best_config.as_ref().unwrap().measured_speedup < 1.0 {
                    // Could update with new config info
                }
            }
        }
    }

    /// Get cache statistics
    pub fn cache_stats(&self) -> (usize, usize) {
        let profiles = self.profiles.lock().unwrap().len();
        let cache = self.autotune_cache.lock().unwrap().len();
        (profiles, cache)
    }
}

/// Global runtime autotuner instance
static RUNTIME_AUTOTUNER: OnceLock<RuntimeAutotuner> = OnceLock::new();

/// Get or create global runtime autotuner
pub fn get_runtime_autotuner() -> &'static RuntimeAutotuner {
    RUNTIME_AUTOTUNER.get_or_init(|| RuntimeAutotuner::new(RuntimeAutotunerConfig::default()))
}

/// Convenience function for runtime decision
pub fn runtime_decide(loop_hash: &str) -> RuntimeDecision {
    get_runtime_autotuner().decide(loop_hash)
}

/// Convenience function to get runtime config
pub fn runtime_get_config(loop_hash: &str, analysis: &crate::layer1::types::DependenceAnalysis) -> Option<RuntimeConfig> {
    get_runtime_autotuner().get_config(loop_hash, analysis)
}

/// Record a runtime measurement
pub fn runtime_record_measurement(loop_hash: &str, kernel_name: &str, cycles: u64, valid: bool) {
    let result = crate::layer2::runtime::MeasurementResult {
        config: "runtime".into(),
        cycles,
        valid,
        timestamp: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs(),
    };
    get_runtime_autotuner().record_measurement(loop_hash, kernel_name, result);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layer1::types::{DependenceAnalysis, LoopKind, DependenceEdge, DependenceType, Direction, EffectSummary, AliasInfo, ReductionInfo, RecurrenceInfo, CrossLoopDependence, NonAffineDependence};

    fn sample_analysis() -> DependenceAnalysis {
        DependenceAnalysis {
            loop_hash: "test".into(),
            edges: vec![],
            loop_kind: LoopKind::Doall,
            reductions: vec![],
            recurrences: vec![],
            alias_info: crate::layer1::types::AliasInfo { may_alias: vec![], must_alias: vec![], no_alias: vec![], disjoint_arrays: vec![] },
            effect_summary: crate::layer1::types::EffectSummary { reads: vec![], writes: vec![], allocates: vec![], throws: false, blocks: false, atomic: false, io: false, unknown: false },
            cross_loop_deps: vec![],
            non_affine_deps: vec![],
        }
    }

    #[test]
    fn test_runtime_decision_cold() {
        let autotuner = RuntimeAutotuner::new(RuntimeAutotunerConfig::default());
        let decision = autotuner.decide("cold_loop");
        assert_eq!(decision, RuntimeDecision::Cold);
    }

    #[test]
    fn test_runtime_decision_warm() {
        let autotuner = RuntimeAutotuner::new(RuntimeAutotunerConfig::default());
        // Simulate warm loop
        for _ in 0..150 {
            autotuner.update_profile("warm_loop", "copy", 1000);
        }
        let decision = autotuner.decide("warm_loop");
        assert_eq!(decision, RuntimeDecision::Warm);
    }

    #[test]
    fn test_runtime_decision_hot() {
        let autotuner = RuntimeAutotuner::new(RuntimeAutotunerConfig::default());
        // Simulate hot loop
        for _ in 0..2000 {
            autotuner.update_profile("hot_loop", "copy", 1000);
        }
        let decision = autotuner.decide("hot_loop");
        assert_eq!(decision, RuntimeDecision::Hot);
    }

    #[test]
    fn test_runtime_config_cold() {
        let autotuner = RuntimeAutotuner::new(RuntimeAutotunerConfig::default());
        let analysis = crate::layer1::types::DependenceAnalysis {
            loop_hash: "test".into(),
            edges: vec![],
            loop_kind: crate::layer1::types::LoopKind::Doall,
            reductions: vec![],
            recurrences: vec![],
            alias_info: crate::layer1::types::AliasInfo { may_alias: vec![], must_alias: vec![], no_alias: vec![], disjoint_arrays: vec![] },
            effect_summary: crate::layer1::types::EffectSummary { reads: vec![], writes: vec![], allocates: vec![], throws: false, blocks: false, atomic: false, io: false, unknown: false },
            cross_loop_deps: vec![],
            non_affine_deps: vec![],
        };

        let config = autotuner.get_config("cold_loop", &analysis);
        assert!(config.is_none()); // Cold returns None (serial)
    }

    #[test]
    fn test_cache_stats() {
        let autotuner = RuntimeAutotuner::new(RuntimeAutotunerConfig::default());
        let (profiles, cache) = autotuner.cache_stats();
        assert_eq!(profiles, 0);
        assert_eq!(cache, 0);
    }

    fn copy_analysis() -> DependenceAnalysis {
        DependenceAnalysis {
            loop_hash: "copy_test".into(),
            edges: vec![],
            loop_kind: LoopKind::Doall,
            reductions: vec![],
            recurrences: vec![],
            alias_info: crate::layer1::types::AliasInfo { may_alias: vec![], must_alias: vec![], no_alias: vec![], disjoint_arrays: vec![] },
            effect_summary: crate::layer1::types::EffectSummary { reads: vec![], writes: vec![], allocates: vec![], throws: false, blocks: false, atomic: false, io: false, unknown: false },
            cross_loop_deps: vec![],
            non_affine_deps: vec![],
        }
    }

    // Item 1: warm path must not panic and must return a real analytic config.
    #[test]
    fn test_warm_path_no_panic_returns_config() {
        let autotuner = RuntimeAutotuner::new(RuntimeAutotunerConfig::default());
        let analysis = copy_analysis();
        // Drive the loop warm (>= 100 executions) via record_measurement.
        for _ in 0..150 {
            autotuner.record_measurement("warm_copy", "copy", MeasurementResult {
                config: "copy".into(),
                cycles: 1000,
                valid: true,
                timestamp: 0,
            });
        }
        assert_eq!(autotuner.decide("warm_copy"), RuntimeDecision::Warm);
        // Warm path uses the analytic model on real "copy" candidates.
        let cfg = autotuner.get_config("warm_copy", &analysis);
        let cfg = cfg.expect("warm path with a known kernel should yield a config");
        assert!(cfg.predicted_log2_speedup > 0.0);
    }

    // Item 1: warm path with an UNKNOWN / unrecorded kernel degrades to None.
    #[test]
    fn test_warm_path_unknown_kernel_degrades() {
        let autotuner = RuntimeAutotuner::new(RuntimeAutotunerConfig::default());
        let analysis = copy_analysis();
        // Warm, but never recorded a kernel identity.
        for _ in 0..150 {
            autotuner.update_profile("warm_unknown", "", 1000);
        }
        assert_eq!(autotuner.decide("warm_unknown"), RuntimeDecision::Warm);
        // Must not panic; degrades to None (serial fallback).
        assert!(autotuner.get_config("warm_unknown", &analysis).is_none());
    }

    // Item 1: hot path must not panic (it runs the real autotuner when a
    // compiler is present, or degrades to None when it is not).
    #[test]
    fn test_hot_path_no_panic() {
        let autotuner = RuntimeAutotuner::new(RuntimeAutotunerConfig::default());
        let analysis = copy_analysis();
        for _ in 0..2000 {
            autotuner.record_measurement("hot_copy", "copy", MeasurementResult {
                config: "copy".into(),
                cycles: 1000,
                valid: true,
                timestamp: 0,
            });
        }
        assert_eq!(autotuner.decide("hot_copy"), RuntimeDecision::Hot);
        // Runs the real autotuner; must not panic. Result may be Some (a
        // measured config) or None (no compiler / nothing beat baseline).
        let cfg = autotuner.get_config("hot_copy", &analysis);
        if let Some(c) = cfg {
            assert!(c.measured_speedup > 0.0);
        }
        // Second call should hit the autotune cache without re-measuring.
        let _ = autotuner.get_config("hot_copy", &analysis);
    }

    // Item 7: record_measurement / get_config round-trip threads the kernel.
    #[test]
    fn test_record_get_config_roundtrip() {
        let autotuner = RuntimeAutotuner::new(RuntimeAutotunerConfig::default());
        let analysis = copy_analysis();
        for _ in 0..150 {
            autotuner.record_measurement("rt_copy", "copy", MeasurementResult {
                config: "copy".into(),
                cycles: 500,
                valid: true,
                timestamp: 0,
            });
        }
        // Kernel identity was recorded and is retrievable.
        assert_eq!(autotuner.kernel_name_for("rt_copy"), Some("copy".to_string()));
        let cfg = autotuner.get_config("rt_copy", &analysis);
        assert!(cfg.is_some());
    }

    // ---------------------------------------------------------------------
    // Decision-tree ladder: cold < warm_threshold (100) <= warm <
    // hot_threshold (1000) <= hot. Every boundary below is asserted against
    // the DOCUMENTED ladder (AGENTS.md §4.3: "cold <100 / warm <1000 / hot
    // ≥1000"), not against whatever the code happens to do — an off-by-one
    // here silently mis-tiers a loop and is a real bug.
    // ---------------------------------------------------------------------

    /// Drive a fresh autotuner's profile for `hash` to exactly `count`
    /// executions, recording `kernel` as the identity (or `""` for none).
    fn drive(autotuner: &RuntimeAutotuner, hash: &str, kernel: &str, count: u64) {
        for _ in 0..count {
            autotuner.update_profile(hash, kernel, 1000);
        }
    }

    /// The exact tier each synthetic execution count must produce.
    fn expected_tier(count: u64) -> RuntimeDecision {
        if count < 100 {
            RuntimeDecision::Cold
        } else if count < 1000 {
            RuntimeDecision::Warm
        } else {
            RuntimeDecision::Hot
        }
    }

    /// The boundary counts: 0 (never executed), 50 (interior cold), 99
    /// (last cold), 100 (first warm), 101 (interior warm), 999 (last warm),
    /// 1000 (first hot), 1001 (interior hot), 5000 (deep hot).
    const LADDER_COUNTS: [u64; 9] = [0, 50, 99, 100, 101, 999, 1000, 1001, 5000];

    #[test]
    fn test_decision_ladder_boundaries() {
        for &count in LADDER_COUNTS.iter() {
            let autotuner = RuntimeAutotuner::new(RuntimeAutotunerConfig::default());
            let hash = format!("ladder_{}", count);
            drive(&autotuner, &hash, "copy", count);
            let got = autotuner.decide(&hash);
            assert_eq!(
                got,
                expected_tier(count),
                "execution_count={} must tier as {:?} (documented ladder: cold<100, warm<1000, hot>=1000), got {:?}",
                count,
                expected_tier(count),
                got
            );
        }
    }

    /// The ladder is exhaustive and monotone: no count maps to two tiers,
    /// and the tier never moves backwards as the count grows. A hole or an
    /// inversion would be a decision-tree bug.
    #[test]
    fn test_decision_ladder_is_monotone_and_total() {
        // One autotuner, one profile per count, so the sweep is a single
        // object rather than 1,200 of them.
        let autotuner = RuntimeAutotuner::new(RuntimeAutotunerConfig::default());
        let mut last: Option<RuntimeDecision> = None;
        for count in 0..1200u64 {
            let hash = format!("mono_{}", count);
            drive(&autotuner, &hash, "copy", count);
            let got = autotuner.decide(&hash);
            assert_eq!(got, expected_tier(count), "count={} tier mismatch", count);
            if let Some(prev) = last {
                let rank = |d: RuntimeDecision| match d {
                    RuntimeDecision::Cold => 0,
                    RuntimeDecision::Warm => 1,
                    RuntimeDecision::Hot => 2,
                };
                assert!(
                    rank(got) >= rank(prev),
                    "ladder went backwards at count={}: {:?} after {:?}",
                    count,
                    got,
                    prev
                );
            }
            last = Some(got);
        }
    }

    /// The thresholds come from the config, not from hardcoded literals:
    /// with warm=10 / hot=20 the same counts must re-tier accordingly.
    #[test]
    fn test_decision_ladder_reads_configured_thresholds() {
        let cfg = RuntimeAutotunerConfig {
            hot_threshold: 20,
            warm_threshold: 10,
            ..RuntimeAutotunerConfig::default()
        };
        for &(count, want) in &[(0u64, RuntimeDecision::Cold), (9, RuntimeDecision::Cold), (10, RuntimeDecision::Warm), (19, RuntimeDecision::Warm), (20, RuntimeDecision::Hot), (21, RuntimeDecision::Hot)] {
            let autotuner = RuntimeAutotuner::new(cfg.clone());
            let hash = format!("cfg_{}", count);
            drive(&autotuner, &hash, "copy", count);
            assert_eq!(
                autotuner.decide(&hash),
                want,
                "with warm=10/hot=20, count={} must be {:?}",
                count,
                want
            );
        }
    }

    /// Kernel identity is recorded PER PROFILE: two loops with different
    /// kernels keep their own identity, and a third, never-recorded loop has
    /// none. Cross-contamination here would emit the wrong kernel's code.
    #[test]
    fn test_kernel_identity_recorded_per_profile() {
        let autotuner = RuntimeAutotuner::new(RuntimeAutotunerConfig::default());
        drive(&autotuner, "loop_copy", "copy", 150);
        drive(&autotuner, "loop_gemm", "gemm", 150);
        // Never recorded at all.
        let _ = autotuner.decide("loop_absent");

        assert_eq!(autotuner.kernel_name_for("loop_copy"), Some("copy".to_string()));
        assert_eq!(autotuner.kernel_name_for("loop_gemm"), Some("gemm".to_string()));
        assert_eq!(autotuner.kernel_name_for("loop_absent"), None);
        // Both are warm, and each warm path must resolve to its OWN kernel.
        assert_eq!(autotuner.decide("loop_copy"), RuntimeDecision::Warm);
        assert_eq!(autotuner.decide("loop_gemm"), RuntimeDecision::Warm);
    }

    /// A recorded kernel identity that is not one of the four emittable
    /// kernels degrades to `None` (serial) at BOTH warm and hot — it must
    /// never reach the emitter, and the hot path must not invoke the
    /// autotuner (no compiler is touched).
    #[test]
    fn test_unknown_recorded_kernel_degrades_to_none() {
        let analysis = copy_analysis();
        for &count in &[150u64, 1000, 1001] {
            let autotuner = RuntimeAutotuner::new(RuntimeAutotunerConfig::default());
            let hash = format!("unknown_{}", count);
            drive(&autotuner, &hash, "not_a_real_kernel", count);
            assert_eq!(
                autotuner.decide(&hash),
                expected_tier(count),
                "count={} tier",
                count
            );
            assert!(
                autotuner.get_config(&hash, &analysis).is_none(),
                "an unrecorded/unknown kernel at count={} must degrade to None (serial), not panic or guess",
                count
            );
        }
    }

    /// A recorded KNOWN kernel behaves differently from an unrecorded one:
    /// at the warm tier the known kernel yields a real analytic config while
    /// the unrecorded one yields `None`. This is the falsifiable half of
    /// "unknown kernels degrade to serial".
    #[test]
    fn test_recorded_known_kernel_differs_from_unrecorded() {
        let autotuner = RuntimeAutotuner::new(RuntimeAutotunerConfig::default());
        let analysis = copy_analysis();
        drive(&autotuner, "known", "copy", 150);
        drive(&autotuner, "unrecorded", "", 150);

        assert_eq!(autotuner.decide("known"), RuntimeDecision::Warm);
        assert_eq!(autotuner.decide("unrecorded"), RuntimeDecision::Warm);

        let known = autotuner.get_config("known", &analysis);
        assert!(
            known.is_some(),
            "a warm loop with a recorded known kernel must yield an analytic config"
        );
        assert!(
            autotuner.get_config("unrecorded", &analysis).is_none(),
            "a warm loop with no recorded kernel identity must degrade to None (serial)"
        );
    }

    /// The cold tier returns `None` (serial) even for a recorded known
    /// kernel — the ladder, not the kernel identity, decides.
    #[test]
    fn test_cold_tier_never_returns_config_even_for_known_kernel() {
        let autotuner = RuntimeAutotuner::new(RuntimeAutotunerConfig::default());
        let analysis = copy_analysis();
        for &count in &[0u64, 1, 50, 99] {
            let hash = format!("cold_{}", count);
            drive(&autotuner, &hash, "copy", count);
            assert_eq!(autotuner.decide(&hash), RuntimeDecision::Cold, "count={}", count);
            assert!(
                autotuner.get_config(&hash, &analysis).is_none(),
                "cold tier (count={}) must return None (serial) even for a known kernel",
                count
            );
        }
    }
}