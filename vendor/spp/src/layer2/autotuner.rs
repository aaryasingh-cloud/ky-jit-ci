//! SPP Layer 2 — Autotuner Integration
//!
//! Integrates the measurement harness with candidate generation to find
//! optimal kernel configurations through empirical measurement.

use crate::layer2::emit::{
    emit_candidates_with_advice, loop_ir_from_analysis, AccelerationAdvice, CompiledKernel,
    TransformCandidate,
};
use crate::layer1::types::{DependenceAnalysis, LoopKind};
use crate::HardwareModel;
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use serde::{Deserialize, Serialize};
use std::process::Command;
use std::time::Duration;

/// Autotuner configuration
#[derive(Debug, Clone)]
pub struct AutotunerConfig {
    pub max_configs_per_kernel: usize,
    pub timeout_secs: u64,
    pub working_sets: Vec<WorkingSetSize>,
}

/// Working set size category
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WorkingSetSize {
    L1,
    L2,
    DRAM,
}

impl WorkingSetSize {
    pub fn element_count(&self) -> usize {
        match self {
            WorkingSetSize::L1 => 2048,    // ~16 KB for doubles
            WorkingSetSize::L2 => 65536,   // ~512 KB for doubles
            WorkingSetSize::DRAM => 8_000_000, // ~64 MB for doubles
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            WorkingSetSize::L1 => "L1",
            WorkingSetSize::L2 => "L2",
            WorkingSetSize::DRAM => "DRAM",
        }
    }
}

impl Default for AutotunerConfig {
    fn default() -> Self {
        Self {
            max_configs_per_kernel: 50,
            timeout_secs: 300,
            working_sets: vec![WorkingSetSize::L1, WorkingSetSize::L2, WorkingSetSize::DRAM],
        }
    }
}

/// Result of autotuning for a single kernel
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutotuneResult {
    pub kernel: String,
    pub best_config: Option<BestConfig>,
    pub all_results: Vec<ConfigResult>,
}

/// Best configuration found
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BestConfig {
    pub tile_size: usize,
    pub simd_width: usize,
    pub thread_count: usize,
    pub speedup: f64,
    /// Cost-model prediction (2^predicted_log2_speedup) kept alongside the
    /// measured value for calibration.
    #[serde(default)]
    pub predicted_speedup: f64,
    pub working_set: WorkingSetSize,
}

/// Result for a single configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfigResult {
    pub tile_size: usize,
    pub simd_width: usize,
    pub thread_count: usize,
    /// Measured speedup (baseline_median / candidate_median). 0.0 when invalid.
    pub speedup: f64,
    /// Cost-model prediction, kept alongside the measured value.
    #[serde(default)]
    pub predicted_speedup: f64,
    pub valid: bool,
    pub working_set: WorkingSetSize,
}

/// Re-export TransformKind from emit for public API
pub use crate::layer2::emit::TransformKind;

/// Re-export TransformParams from emit for public API
pub use crate::layer2::emit::TransformParams;

/// Main autotuner
pub struct Autotuner {
    config: AutotunerConfig,
    hw_model: HardwareModel,
    /// Layer 5 acceleration advice (prefetch twins, schedule clause, extra
    /// tiles) applied to the candidate catalog before measurement. Default
    /// is empty — the plain catalog — so the bench's exact-match path is
    /// unaffected unless a caller opts in.
    advice: AccelerationAdvice,
}

impl Autotuner {
    pub fn new(config: AutotunerConfig) -> Self {
        let hw_model = HardwareModel::detect_cached().clone();
        Self {
            config,
            hw_model,
            advice: AccelerationAdvice::default(),
        }
    }

    /// Attach Layer 5 advice (see [`Autotuner::advice`]). Consumes self so
    /// the builder reads at the call site.
    pub fn with_advice(mut self, advice: AccelerationAdvice) -> Self {
        self.advice = advice;
        self
    }

    /// Run autotuning for a kernel
    pub fn autotune(&self, kernel: &str, analysis: &DependenceAnalysis) -> AutotuneResult {
        // `kernel` is caller-chosen (public API); the analysis path only
        // lowers the four measured kernels. An unknown name degrades to an
        // empty result (best_config: None) instead of panicking.
        let loop_ir = match loop_ir_from_analysis(analysis, kernel) {
            Ok(ir) => ir,
            Err(e) => {
                eprintln!("autotune: {}", e);
                return AutotuneResult {
                    kernel: kernel.to_string(),
                    best_config: None,
                    all_results: Vec::new(),
                };
            }
        };
        let candidates = emit_candidates_with_advice(&loop_ir, &self.hw_model, &self.advice);

        // Filter and limit candidates
        let mut filtered = self.filter_candidates(candidates, &self.config);
        filtered.truncate(self.config.max_configs_per_kernel);

        // Detect a C compiler once. If none exists, every result is invalid
        // (we never fabricate a number).
        let compiler = detect_compiler();

        // Compile the untransformed baseline once; reused across candidates.
        let baseline = compiler.as_ref().and_then(|cc| {
            let base = crate::layer2::emit::emit_baseline(&loop_ir);
            compile_binary(cc, kernel, &base.source, &base.cflags, "base")
        });

        let mut all_results = Vec::new();
        let mut best: Option<BestConfig> = None;
        let mut best_speedup = 1.0;

        for candidate in &filtered {
            let predicted = 2.0_f64.powf(candidate.code.predicted_log2_speedup);
            // Compile the candidate once (unique tag per config).
            let tag = format!("cand_{}_{}_{}", candidate.code.tile_size, candidate.code.simd_width, candidate.code.thread_count);
            let cand_bin = compiler
                .as_ref()
                .and_then(|cc| compile_binary(cc, kernel, &candidate.code.source, &candidate.code.cflags, &tag));

            for ws in &self.config.working_sets {
                let result = self.measure_candidate(kernel, baseline.as_ref(), cand_bin.as_ref(), candidate, *ws);
                all_results.push(ConfigResult {
                    tile_size: candidate.code.tile_size,
                    simd_width: candidate.code.simd_width,
                    thread_count: candidate.code.thread_count,
                    speedup: result.speedup,
                    predicted_speedup: predicted,
                    valid: result.valid,
                    working_set: *ws,
                });

                if result.valid && result.speedup > best_speedup {
                    best_speedup = result.speedup;
                    best = Some(BestConfig {
                        tile_size: candidate.code.tile_size,
                        simd_width: candidate.code.simd_width,
                        thread_count: candidate.code.thread_count,
                        speedup: result.speedup,
                        predicted_speedup: predicted,
                        working_set: *ws,
                    });
                }
            }
        }

        AutotuneResult {
            kernel: kernel.to_string(),
            best_config: best,
            all_results,
        }
    }

    /// Filter candidates based on config
    fn filter_candidates(&self, candidates: Vec<TransformCandidate>, config: &AutotunerConfig) -> Vec<TransformCandidate> {
        // Keep only practical configurations
        candidates.into_iter()
            .filter(|c| {
                // Must have valid speedup prediction
                c.code.predicted_log2_speedup > 0.0 &&
                // Reasonable tile sizes
                c.code.tile_size <= 256 &&
                // Reasonable thread counts
                c.code.thread_count <= 64
            })
            .collect()
    }

    /// Measure a candidate against the compiled baseline via the real protocol.
    /// Returns an invalid result (never a fabricated number) if either binary
    /// is missing or any execution fails.
    fn measure_candidate(
        &self,
        kernel: &str,
        baseline: Option<&CompiledBinary>,
        candidate: Option<&CompiledBinary>,
        cand: &TransformCandidate,
        ws: WorkingSetSize,
    ) -> MeasurementResult {
        let _ = (kernel, cand);
        let (baseline, candidate) = match (baseline, candidate) {
            (Some(b), Some(c)) => (b, c),
            _ => return MeasurementResult { speedup: 0.0, valid: false },
        };
        let n = ws.element_count();
        let repeat = repeat_for(n);
        match run_protocol(&baseline.path, &candidate.path, n, repeat) {
            Some(speedup) => MeasurementResult { speedup, valid: true },
            None => MeasurementResult { speedup: 0.0, valid: false },
        }
    }
}

/// Result of measuring a candidate
struct MeasurementResult {
    speedup: f64,
    valid: bool,
}

/// A compiled measurement binary.
struct CompiledBinary {
    path: String,
}

/// Detect an available C compiler (cc, then gcc, then clang).
pub fn detect_compiler() -> Option<String> {
    for cc in ["cc", "gcc", "clang"] {
        let ok = Command::new(cc)
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if ok {
            return Some(cc.to_string());
        }
    }
    None
}

/// The generated-artifact directory for autotune compilations
/// (`spp/bench/generated/autotune/`).
fn autotune_dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("bench/generated/autotune")
}

/// Internal repeat count so a single spawn does enough work that kernel time
/// dominates process-spawn overhead.
fn repeat_for(n: usize) -> usize {
    const TARGET_ELEMS: usize = 4_000_000;
    (TARGET_ELEMS / n.max(1)).max(1)
}

/// Compile an emitted kernel source + a timing driver into a binary.
fn compile_binary(compiler: &str, kernel: &str, source: &str, cflags: &[String], tag: &str) -> Option<CompiledBinary> {
    let dir = autotune_dir();
    fs::create_dir_all(&dir).ok()?;
    let src_path = dir.join(format!("{}_{}.c", tag, kernel));
    let drv_path = dir.join(format!("{}_driver.c", tag));
    let bin_path = dir.join(format!("{}_{}", tag, kernel));
    fs::write(&src_path, source).ok()?;
    fs::write(&drv_path, make_driver(kernel)).ok()?;

    let mut cmd = Command::new(compiler);
    for f in cflags {
        cmd.arg(f);
    }
    // Honesty flags — applied to EVERY compile here, baseline AND candidates,
    // for the same reason as the bench harness's `compile_kernel`: at -O2 gcc
    // rewrites a scalar copy loop into a tail `jmp memcpy`
    // (`-ftree-loop-distribute-patterns`, enabled at -O2), and glibc's memcpy
    // is an AVX-512 ifunc on this host — so an un-flagged "scalar" baseline is
    // already vectorized and every measured speedup is measured against that.
    // The two vectorize flags keep scalar candidates (and the scalar tails of
    // SIMD candidates) scalar under -march=native; explicit intrinsics are
    // unaffected by any of the three.
    cmd.args(&[
        "-fno-tree-loop-distribute-patterns",
        "-fno-tree-vectorize",
        "-fno-tree-slp-vectorize",
    ]);
    cmd.arg("-o").arg(&bin_path);
    cmd.arg(&src_path).arg(&drv_path);
    cmd.arg("-lm"); // math for the driver's isqrt/icbrt helpers

    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(CompiledBinary { path: bin_path.to_string_lossy().to_string() })
}

/// Generate a timing driver for one of the four kernels. Allocates and
/// deterministically initializes its arrays, runs the kernel `repeat` times
/// under CLOCK_MONOTONIC_RAW, and prints the elapsed nanoseconds.
fn make_driver(kernel: &str) -> String {
    let (decl, alloc, init, call) = match kernel {
        "copy" => (
            "void kernel_copy(const double* restrict a, double* restrict b, long n);",
            "double* a = (double*)aligned_alloc(64, (size_t)n*8); double* b = (double*)aligned_alloc(64, (size_t)n*8);",
            "for (long i=0;i<n;i++) a[i] = (double)((i*2654435761u) % 1000) / 1000.0;",
            "kernel_copy(a, b, n);",
        ),
        "strided_copy" => (
            "void kernel_strided_copy(const double* restrict a, double* restrict b, long n, long stride);",
            "long stride = 4; double* a = (double*)aligned_alloc(64, (size_t)n*stride*8); double* b = (double*)aligned_alloc(64, (size_t)n*8);",
            "for (long i=0;i<n*stride;i++) a[i] = (double)((i*2654435761u) % 1000) / 1000.0;",
            "kernel_strided_copy(a, b, n, stride);",
        ),
        "transpose" => (
            "void kernel_transpose(const double* restrict a, double* restrict b, long rows, long cols);",
            "long side = isqrt(n); if (side < 1) side = 1; double* a = (double*)aligned_alloc(64, (size_t)side*side*8); double* b = (double*)aligned_alloc(64, (size_t)side*side*8);",
            "for (long i=0;i<side*side;i++) a[i] = (double)((i*2654435761u) % 1000) / 1000.0;",
            "kernel_transpose(a, b, side, side);",
        ),
        "gemm" => (
            "void kernel_gemm(const double* restrict A, const double* restrict B, double* restrict C, long M, long N, long K);",
            "long d = icbrt(n); if (d < 4) d = 4; double* A=(double*)aligned_alloc(64,(size_t)d*d*8); double* B=(double*)aligned_alloc(64,(size_t)d*d*8); double* C=(double*)aligned_alloc(64,(size_t)d*d*8);",
            "for (long i=0;i<d*d;i++){A[i]=(double)((i*2654435761u)%1000)/1000.0; B[i]=(double)(((i+7u)*40503u)%1000)/1000.0; C[i]=0.0;}",
            "kernel_gemm(A, B, C, d, d, d);",
        ),
        _ => ("", "", "", ""),
    };
    format!(
        r#"
#define _GNU_SOURCE
#include <stdlib.h>
#include <stdio.h>
#include <time.h>
#include <math.h>
{decl}
static long isqrt(long x){{ if(x<1) return 1; long r=(long)sqrt((double)x); while(r>1 && r*r>x) r--; while((r+1)*(r+1)<=x) r++; return r; }}
static long icbrt(long x){{ if(x<1) return 1; long r=(long)cbrt((double)x); while(r>1 && r*r*r>x) r--; while((r+1)*(r+1)*(r+1)<=x) r++; return r; }}
int main(int argc, char** argv) {{
    long n = argc > 1 ? atol(argv[1]) : 2048;
    long repeat = argc > 2 ? atol(argv[2]) : 1;
    {alloc}
    {init}
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t0);
    for (long r = 0; r < repeat; r++) {{ {call} }}
    clock_gettime(CLOCK_MONOTONIC_RAW, &t1);
    unsigned long long ns = (unsigned long long)(t1.tv_sec - t0.tv_sec) * 1000000000ULL + (unsigned long long)(t1.tv_nsec - t0.tv_nsec);
    printf("%llu\n", ns);
    return 0;
}}
"#,
        decl = decl,
        alloc = alloc,
        init = init,
        call = call
    )
}

/// Run one binary, returning the elapsed nanoseconds it reports.
fn run_binary(bin: &str, n: usize, repeat: usize) -> Option<u64> {
    let out = Command::new(bin)
        .arg(n.to_string())
        .arg(repeat.to_string())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout);
    s.trim().parse::<u64>().ok()
}

/// Measurement protocol: warmup 10, measure 100, interleaved baseline/candidate,
/// median-based speedup. Returns None on any execution failure.
fn run_protocol(baseline_bin: &str, candidate_bin: &str, n: usize, repeat: usize) -> Option<f64> {
    const WARMUP: usize = 10;
    const MEASURE: usize = 100;
    for _ in 0..WARMUP {
        run_binary(baseline_bin, n, repeat)?;
        run_binary(candidate_bin, n, repeat)?;
    }
    let mut base_times = Vec::with_capacity(MEASURE);
    let mut cand_times = Vec::with_capacity(MEASURE);
    for _ in 0..MEASURE {
        base_times.push(run_binary(baseline_bin, n, repeat)?);
        cand_times.push(run_binary(candidate_bin, n, repeat)?);
    }
    let base_med = median_u64(&base_times);
    let cand_med = median_u64(&cand_times);
    if cand_med == 0 {
        return None;
    }
    Some(base_med as f64 / cand_med as f64)
}

fn median_u64(times: &[u64]) -> u64 {
    let mut s = times.to_vec();
    s.sort_unstable();
    s[s.len() / 2]
}

/// Save autotune results to file
pub fn save_results(results: &[AutotuneResult], path: &Path) -> std::io::Result<()> {
    let json = serde_json::to_string_pretty(results)?;
    fs::write(path, json)
}

/// Load autotune results from file
pub fn load_results(path: &Path) -> std::io::Result<Vec<AutotuneResult>> {
    let json = fs::read_to_string(path)?;
    serde_json::from_str(&json).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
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
            alias_info: AliasInfo { may_alias: vec![], must_alias: vec![], no_alias: vec![], disjoint_arrays: vec![] },
            effect_summary: EffectSummary { reads: vec![], writes: vec![], allocates: vec![], throws: false, blocks: false, atomic: false, io: false, unknown: false },
            cross_loop_deps: vec![],
            non_affine_deps: vec![],
        }
    }

    #[test]
    fn test_autotuner_config_default() {
        let config = AutotunerConfig::default();
        assert_eq!(config.max_configs_per_kernel, 50);
        assert_eq!(config.timeout_secs, 300);
        assert_eq!(config.working_sets.len(), 3);
    }

    // Roadmap 10: real end-to-end autotune of the "copy" kernel — compile the
    // candidate C, run the measurement protocol, and compute a real speedup.
    // Skips gracefully (but still asserts the API contract) if no C compiler
    // exists on the machine.
    #[test]
    fn test_autotune_copy_smoke() {
        if detect_compiler().is_none() {
            eprintln!("no C compiler available; skipping autotune smoke test");
            // API contract still holds: an empty/invalid result, never a panic.
            let autotuner = Autotuner::new(AutotunerConfig::default());
            let result = autotuner.autotune("copy", &sample_analysis());
            assert_eq!(result.kernel, "copy");
            assert!(result.all_results.iter().all(|r| !r.valid));
            assert!(result.best_config.is_none());
            return;
        }

        let config = AutotunerConfig {
            max_configs_per_kernel: 3,
            timeout_secs: 180,
            working_sets: vec![WorkingSetSize::DRAM],
        };
        let autotuner = Autotuner::new(config.clone());
        let result = autotuner.autotune("copy", &sample_analysis());

        for r in &result.all_results {
            eprintln!(
                "copy tile={} simd={} threads={} ws={:?}: measured={:.3} predicted={:.3} valid={}",
                r.tile_size, r.simd_width, r.thread_count, r.working_set, r.speedup, r.predicted_speedup, r.valid
            );
        }

        // Real compilation + execution must have produced at least one valid
        // measurement.
        assert!(
            result.all_results.iter().any(|r| r.valid),
            "no valid measurements — did candidate compilation fail?"
        );

        // Consistency: the untransformed baseline measured against itself must
        // be ≈ 1.0 (proves the harness measures reality, not noise). The
        // baseline is the unique candidate with no SIMD and one thread.
        if let Some(b) = result
            .all_results
            .iter()
            .find(|r| r.simd_width == 0 && r.thread_count == 1 && r.valid)
        {
            eprintln!("baseline-vs-baseline speedup = {:.4}", b.speedup);
            assert!(
                (b.speedup - 1.0).abs() < 0.4,
                "baseline vs baseline should be ≈ 1.0, got {}",
                b.speedup
            );
        }

        // A positive measured speedup: for the memory-bound (DRAM) working set,
        // the SIMD+parallel copy must beat the serial baseline.
        let best = result.best_config.expect("a measured best config should exist for copy@DRAM");
        eprintln!(
            "best: tile={} simd={} threads={} speedup={:.3} (predicted {:.3})",
            best.tile_size, best.simd_width, best.thread_count, best.speedup, best.predicted_speedup
        );
        assert!(
            best.speedup > 1.0,
            "expected a positive measured speedup, got {}",
            best.speedup
        );

        // Layer 5 advice: prefetch twins of the parallel candidates compile
        // and get measured — the advice path is real end to end.
        let advised = Autotuner::new(AutotunerConfig { working_sets: vec![WorkingSetSize::L1], ..config.clone() })
            .with_advice(crate::layer2::emit::AccelerationAdvice { prefetch_distance: Some(8), ..Default::default() });
        let advised_result = advised.autotune("copy", &sample_analysis());
        assert!(!advised_result.all_results.is_empty());
    }
}