//! SPP Layer 5 — Acceleration
//!
//! Acceleration components:
//! - Portable vector IR (LLVM VPlan / MLIR vector dialect)
//! - Software prefetch
//! - Cache-blocked tiling
//! - GPU transfer cost model (PCIe vs compute tradeoff)
//! - CPU/GPU partitioning
//! - Concurrency engine (scheduling, sync, reductions, alignment, strip-mining)
//! - Vectorization engine (SIMD, conditionals, reductions, cycle-breaking)

use crate::layer1::types::DependenceAnalysis;
use crate::layer2::Version;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Portable vector IR (LLVM VPlan / MLIR vector dialect)
pub mod vector_ir {
    use super::*;

    /// Vector IR representation
    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct VectorIR {
        pub operations: Vec<VectorOp>,
        pub vector_width: usize,
        pub mask_register: Option<String>,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub enum VectorOp {
        Add { dst: String, src1: String, src2: String },
        Mul { dst: String, src1: String, src2: String },
        FAdd { dst: String, src1: String, src2: String },
        FMul { dst: String, src1: String, src2: String },
        Load { dst: String, base: String, offset: String, mask: Option<String> },
        Store { base: String, offset: String, src: String, mask: Option<String> },
        Compare { dst: String, src1: String, src2: String, predicate: ComparePredicate },
        Blend { dst: String, mask: String, true_val: String, false_val: String },
        Reduce { dst: String, src: String, op: ReduceOp },
        Shuffle { dst: String, src: String, indices: Vec<usize> },
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub enum ComparePredicate {
        Eq, Lt, Le, Gt, Ge, Ne,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub enum ReduceOp {
        Add, Mul, FAdd, FMul, Min, Max, And, Or,
    }

    impl VectorIR {
        pub fn new(vector_width: usize) -> Self {
            Self {
                operations: Vec::new(),
                vector_width,
                mask_register: None,
            }
        }

        pub fn add_op(&mut self, op: VectorOp) {
            self.operations.push(op);
        }

        /// Select vector length based on hardware
        pub fn select_vector_length(hardware_width: usize, trip_count: usize) -> usize {
            hardware_width.min(trip_count * 8) // Simplified
        }

        /// Lower the portable vector IR to C with SSE2/AVX/AVX-512
        /// intrinsics — the spec §6.1 lowering: the ISA-specific part is
        /// one naming table, not three emitters. One C statement per op.
        pub fn lower_to_c(&self) -> String {
            let (p, w) = match self.vector_width {
                128 => ("_mm", "128"),
                256 => ("_mm256", "256"),
                _ => ("_mm512", "512"),
            };
            let mut out = String::new();
            for op in &self.operations {
                match op {
                    VectorOp::Load { dst, base, offset, mask } => {
                        let mask_name = mask.as_deref().unwrap_or("");
                        if mask.is_some() && self.vector_width == 512 {
                            out.push_str(&format!("__m{w}d {dst} = _mm512_mask_loadu_pd(_mm512_setzero_pd(), {mask_name}, &{base}[{offset}]);\n"));
                        } else {
                            if mask.is_some() { out.push_str("/* masked load requires AVX-512 */\n"); }
                            out.push_str(&format!("__m{w}d {dst} = {p}_loadu_pd(&{base}[{offset}]);\n"));
                        }
                    }
                    VectorOp::Store { base, offset, src, mask } => {
                        if mask.is_some() { out.push_str("/* masked store requires AVX-512 */\n"); }
                        out.push_str(&format!("{p}_storeu_pd(&{base}[{offset}], {src});\n"));
                    }
                    VectorOp::Add { dst, src1, src2 } | VectorOp::FAdd { dst, src1, src2 } =>
                        out.push_str(&format!("__m{w}d {dst} = {p}_add_pd({src1}, {src2});\n")),
                    VectorOp::Mul { dst, src1, src2 } | VectorOp::FMul { dst, src1, src2 } =>
                        out.push_str(&format!("__m{w}d {dst} = {p}_mul_pd({src1}, {src2});\n")),
                    VectorOp::Compare { dst, src1, src2, predicate } => {
                        let pred = match predicate {
                            ComparePredicate::Eq => "_CMP_EQ_OQ", ComparePredicate::Lt => "_CMP_LT_OQ",
                            ComparePredicate::Le => "_CMP_LE_OQ", ComparePredicate::Gt => "_CMP_GT_OQ",
                            ComparePredicate::Ge => "_CMP_GE_OQ", ComparePredicate::Ne => "_CMP_NEQ_OQ",
                        };
                        out.push_str(&format!("__m{w}d {dst} = {p}_cmp_pd({src1}, {src2}, {pred});\n"));
                    }
                    VectorOp::Blend { dst, mask, true_val, false_val } =>
                        out.push_str(&format!("__m{w}d {dst} = {p}_blendv_pd({false_val}, {true_val}, {mask});\n")),
                    VectorOp::Reduce { dst, src, op } => {
                        let lanes = self.vector_width / 64;
                        let (init, body) = match op {
                            ReduceOp::Add | ReduceOp::FAdd => ("0.0", format!("s += partials[i];")),
                            ReduceOp::Mul | ReduceOp::FMul => ("1.0", format!("s *= partials[i];")),
                            ReduceOp::Min => ("partials[0]", format!("s = fmin(s, partials[i]);")),
                            ReduceOp::Max => ("partials[0]", format!("s = fmax(s, partials[i]);")),
                            ReduceOp::And => ("0.0", format!("s = s && partials[i];")),
                            ReduceOp::Or => ("0.0", format!("s = s || partials[i];")),
                        };
                        out.push_str(&format!("double partials[{lanes}]; {p}_storeu_pd(partials, {src}); double s = {init}; for (int i = 0; i < {lanes}; i++) {{ {body} }} double {dst} = s;\n"));
                    }
                    VectorOp::Shuffle { dst, src, indices } => {
                        let imm: i64 = indices.iter().take(2).enumerate().map(|(i, &x)| ((x & 1) as i64) << i).sum();
                        out.push_str(&format!("__m{w}d {dst} = {p}_permute_pd({src}, {imm});\n"));
                    }
                }
            }
            out
        }
    }
}

/// Software prefetch
pub mod prefetch {
    use super::*;

    /// Prefetcher for cache optimization
    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct Prefetcher {
        pub distance: usize,
        pub strategy: PrefetchStrategy,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub enum PrefetchStrategy {
        /// Prefetch next N iterations
        NextIterations(usize),
        /// Prefetch based on reuse distance
        ReuseDistance(usize),
        /// Adaptive based on miss rate
        Adaptive,
    }

    impl Prefetcher {
        pub fn new() -> Self {
            Self {
                distance: 4,
                strategy: PrefetchStrategy::NextIterations(4),
            }
        }

        /// Prefetch distance in elements: one cache line (64 B) ahead —
        /// the line-ahead default; the autotuner measures whether it pays.
        pub fn recommended_distance(element_size: usize) -> usize {
            ((64 + element_size.max(1) - 1) / element_size.max(1)).clamp(1, 64)
        }

        /// Generate prefetch instructions
        pub fn generate_prefetches(&self, loop_nest: &[usize], base_addr: &str, stride: usize) -> Vec<String> {
            let mut prefetches = Vec::new();
            for level in loop_nest {
                match &self.strategy {
                    PrefetchStrategy::NextIterations(n) => {
                        prefetches.push(format!(
                            "__builtin_prefetch((char*){} + {}, 0, 3);",
                            base_addr,
                            n * stride * level
                        ));
                    }
                    PrefetchStrategy::ReuseDistance(d) => {
                        prefetches.push(format!(
                            "__builtin_prefetch((char*){} + {}, 0, 3);",
                            base_addr,
                            d * stride
                        ));
                    }
                    PrefetchStrategy::Adaptive => {
                        prefetches.push(format!("__builtin_prefetch((char*){}, 0, 3);", base_addr));
                    }
                }
            }
            prefetches
        }
    }
}

/// Cache-blocked tiling
pub mod tiling {
    use super::*;

    /// Cache-blocked tiler
    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct Tiler {
        pub cache_sizes: Vec<usize>,
        pub tile_sizes: Vec<usize>,
    }

    impl Tiler {
        pub fn new(cache_sizes: Vec<usize>) -> Self {
            Self {
                cache_sizes,
                tile_sizes: Vec::new(),
            }
        }

        /// Compute optimal tile sizes for the cache hierarchy.
        ///
        /// A depth-`d` nest tiled uniformly by T per dimension touches
        /// ~T^d * num_arrays * element_size bytes, so T is the d-th root
        /// of the available cache over the per-element working set. (The
        /// old depth-1 formula gave a 3-D nest tile of ~3072 where the
        /// right L1 tile is ~55 — 2 arrays of doubles, 48 KiB L1d.)
        pub fn compute_tile_sizes(&mut self, element_size: usize, num_arrays: usize, depth: usize) -> Vec<usize> {
            let mut tiles = Vec::new();

            for &cache in self.cache_sizes.iter() {
                // Reserve cache for the working set
                let working_set = element_size * num_arrays;
                let available = cache.saturating_sub(working_set);
                let tile = ((available as f64) / (num_arrays as f64 * element_size as f64))
                    .powf(1.0 / depth.max(1) as f64);
                tiles.push((tile as usize).clamp(16, 4096));
            }

            self.tile_sizes = tiles.clone();
            tiles
        }

        /// The tiles to advise the emitter with: clamped to the sane
        /// emitter range [16, 128], deduplicated, sorted.
        pub fn advice_tile_sizes(&self) -> Vec<usize> {
            let mut t: Vec<usize> = self.tile_sizes.iter().copied().filter(|&t| (16..=128).contains(&t)).collect();
            t.sort();
            t.dedup();
            t
        }

        /// Generate tiled loop nest
        pub fn generate_tiled_loop(&self, original_loops: &[LoopBounds]) -> Vec<LoopBounds> {
            let mut tiled = Vec::new();

            for (i, bounds) in original_loops.iter().enumerate() {
                if i < self.tile_sizes.len() {
                    let tile = self.tile_sizes[i];
                    tiled.push(LoopBounds {
                        lo: bounds.lo,
                        hi: bounds.hi,
                        step: bounds.step,
                        outer: Some(Box::new(bounds.clone())),
                        inner: Some(Box::new(LoopBounds::new(0, tile, 1))),
                        tile_size: tile,
                    });
                } else {
                    tiled.push(bounds.clone());
                }
            }

            tiled
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct LoopBounds {
        pub lo: usize,
        pub hi: usize,
        pub step: usize,
        pub outer: Option<Box<LoopBounds>>,
        pub inner: Option<Box<LoopBounds>>,
        pub tile_size: usize,
    }

    impl LoopBounds {
        pub fn new(lo: usize, hi: usize, step: usize) -> Self {
            Self {
                lo,
                hi,
                step,
                outer: None,
                inner: None,
                tile_size: 0,
            }
        }
    }
}

/// GPU transfer cost model
pub mod gpu_cost_model {
    use super::*;

    /// GPU cost model for offload decisions
    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct GpuCostModel {
        pub pcie_bandwidth_gb_s: f64,
        pub gpu_compute_tflops: f64,
        pub cpu_compute_tflops: f64,
        pub transfer_overhead_us: f64,
        pub kernel_launch_overhead_us: f64,
    }

    impl GpuCostModel {
        pub fn new() -> Self {
            Self {
                pcie_bandwidth_gb_s: 16.0,  // PCIe 4.0 x16
                gpu_compute_tflops: 10.0,
                cpu_compute_tflops: 1.0,
                transfer_overhead_us: 5.0,
                kernel_launch_overhead_us: 10.0,
            }
        }

        /// Total time = Transfer + Compute
        pub fn total_time(&self, data_size_bytes: usize, flops: usize) -> f64 {
            let t_transfer = data_size_bytes as f64 / (self.pcie_bandwidth_gb_s * 1e9) + self.transfer_overhead_us * 1e-6;
            let t_compute = (flops as f64 / (self.gpu_compute_tflops * 1e12)) + self.kernel_launch_overhead_us * 1e-6;
            t_transfer + t_compute
        }

        /// CPU time for comparison
        pub fn cpu_time(&self, flops: usize) -> f64 {
            flops as f64 / (self.cpu_compute_tflops * 1e12)
        }

        /// Offload decision
        pub fn should_offload(&self, data_size_bytes: usize, flops: usize) -> bool {
            self.total_time(data_size_bytes, flops) < self.cpu_time(flops)
        }

        /// Speedup estimate
        pub fn speedup(&self, data_size_bytes: usize, flops: usize) -> f64 {
            self.cpu_time(flops) / self.total_time(data_size_bytes, flops)
        }
    }
}

/// CPU/GPU partitioning
pub mod cpu_gpu_partition {
    use super::*;

    /// CPU/GPU partitioner
    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct Partitioner {
        pub gpu_model: crate::layer5::gpu_cost_model::GpuCostModel,
    }

    impl Partitioner {
        pub fn new(gpu_model: crate::layer5::gpu_cost_model::GpuCostModel) -> Self {
            Self { gpu_model }
        }

        /// Partition work between CPU and GPU
        pub fn partition(&self, total_work: usize, data_size: usize) -> Partition {
            let gpu_fraction = self.compute_gpu_fraction(total_work, data_size);
            let gpu_work = (total_work as f64 * gpu_fraction) as usize;
            let cpu_work = total_work - gpu_work;

            Partition { cpu_work, gpu_work, gpu_fraction }
        }

        fn compute_gpu_fraction(&self, work: usize, data_size: usize) -> f64 {
            if !self.gpu_model.should_offload(data_size, work) {
                return 0.0;
            }

            // Heuristic: more work -> more GPU
            let work_factor = (work as f64 / 1e6).min(1.0);
            let speedup = self.gpu_model.speedup(data_size, work);
            (work_factor * speedup / 10.0).min(1.0)
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct Partition {
        pub cpu_work: usize,
        pub gpu_work: usize,
        pub gpu_fraction: f64,
    }
}

/// Concurrency engine (scheduling, sync, reductions, alignment, strip-mining)
pub mod concurrency {
    use super::*;

    /// Concurrency engine
    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct ConcurrencyEngine {
        pub hardware: crate::layer3::HardwareModel,
    }

    impl ConcurrencyEngine {
        pub fn new(hardware: crate::layer3::HardwareModel) -> Self {
            Self { hardware }
        }

        /// Generate scheduling code.
        ///
        /// OpenMP has no work-stealing clause; guided is the documented
        /// closest approximation.
        pub fn generate_schedule(&self, policy: SchedulePolicy, work: usize) -> ScheduleCode {
            match policy {
                SchedulePolicy::Static => ScheduleCode {
                    code: "schedule(static)".into(),
                    overhead_cycles: 10,
                },
                SchedulePolicy::Dynamic => ScheduleCode {
                    code: "schedule(dynamic)".into(),
                    overhead_cycles: 100,
                },
                SchedulePolicy::Guided => ScheduleCode {
                    code: "schedule(guided)".into(),
                    overhead_cycles: 50,
                },
                SchedulePolicy::WorkStealing => ScheduleCode {
                    code: "schedule(guided)".into(),
                    overhead_cycles: 200,
                },
            }
        }

        /// Generate synchronization primitives
        pub fn generate_sync(&self, kind: SyncKind) -> SyncCode {
            match kind {
                SyncKind::Barrier => SyncCode {
                    code: "#pragma omp barrier".into(),
                    cycles: self.hardware.sync.barrier_cycles,
                },
                SyncKind::Atomic => SyncCode {
                    code: "#pragma omp atomic".into(),
                    cycles: self.hardware.sync.atomic_cycles,
                },
                SyncKind::LockFree => SyncCode {
                    code: "/* lock-free: no synchronization point required */".into(),
                    cycles: self.hardware.sync.atomic_cycles * 2,
                },
            }
        }

        /// Generate reduction code
        pub fn generate_reduction(&self, op: ReduceOp, data: &str, workers: usize) -> String {
            match op {
                ReduceOp::Sum => format!("#pragma omp parallel for num_threads({workers}) reduction(+:{data})"),
                ReduceOp::Product => format!("#pragma omp parallel for num_threads({workers}) reduction(*:{data})"),
                ReduceOp::Min => format!("#pragma omp parallel for num_threads({workers}) reduction(min:{data})"),
                ReduceOp::Max => format!("#pragma omp parallel for num_threads({workers}) reduction(max:{data})"),
                ReduceOp::Custom(name) => {
                    format!("#pragma omp parallel for num_threads({workers}) reduction({name}:{data})")
                }
            }
        }

        /// Alignment for dependence resolution
        pub fn align_dependences(&self, dependences: &[Dependence]) -> AlignmentResult {
            // Build alignment graph and check for zero-distance cycles
            let has_zero_cycle = dependences.iter().any(|d| d.distance == 0 && d.cyclic);

            AlignmentResult {
                aligned: !has_zero_cycle,
                transformations: if has_zero_cycle {
                    vec![]
                } else {
                    vec!["align: shift the iteration space by the cycle distance".into()]
                },
            }
        }

        /// Strip-mining for parallelism
        pub fn strip_mine(&self, loop_bounds: LoopBounds, dependence_distance: usize) -> StripMinedLoop {
            let strip_size = dependence_distance.max(1);
            StripMinedLoop {
                strip_loop: LoopBounds::new(loop_bounds.lo, loop_bounds.hi, strip_size),
                element_loop: LoopBounds::new(0, strip_size, 1),
            }
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub enum SchedulePolicy {
        Static,
        Dynamic,
        Guided,
        WorkStealing,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct ScheduleCode {
        pub code: String,
        pub overhead_cycles: u64,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub enum SyncKind {
        Barrier,
        Atomic,
        LockFree,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct SyncCode {
        pub code: String,
        pub cycles: u64,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub enum ReduceOp {
        Sum,
        Product,
        Min,
        Max,
        Custom(String),
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct Dependence {
        pub distance: usize,
        pub cyclic: bool,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct AlignmentResult {
        pub aligned: bool,
        pub transformations: Vec<String>,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct LoopBounds {
        pub lo: usize,
        pub hi: usize,
        pub step: usize,
    }

    impl LoopBounds {
        pub fn new(lo: usize, hi: usize, step: usize) -> Self {
            Self { lo, hi, step }
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct StripMinedLoop {
        pub strip_loop: LoopBounds,
        pub element_loop: LoopBounds,
    }
}

/// Vectorization engine (SIMD, conditionals, reductions, cycle-breaking)
pub mod vectorization {
    use super::*;

    /// Vectorization engine
    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct VectorizationEngine {
        pub hardware_width: usize,
    }

    impl VectorizationEngine {
        /// Create an engine. `hardware_width` is in BITS — pass
        /// `hardware.simd.max_vector_width_bits`.
        pub fn new(hardware_width: usize) -> Self {
            Self { hardware_width }
        }

        /// Check if loop can be vectorized
        pub fn can_vectorize(&self, analysis: &DependenceAnalysis) -> bool {
            // Vector execution preserves lexically forward dependences
            // Only sequential loops with acyclic dependence graphs can be vectorized
            let acyclic = analysis.edges.iter().all(|e| {
                !matches!(e.dep_type, crate::layer1::types::DependenceType::Exact(_) | crate::layer1::types::DependenceType::Bounded(_))
                    || e.direction.iter().all(|d| matches!(d, crate::layer1::types::Direction::Eq | crate::layer1::types::Direction::Gt))
            });
            acyclic
        }

        /// Lower a populated [`vector_ir::VectorIR`] to C.
        pub fn vectorize(&self, ir: &vector_ir::VectorIR) -> VectorizedCode {
            VectorizedCode {
                code: ir.lower_to_c(),
                vector_length: ir.vector_width.min(self.hardware_width),
                masked: ir.mask_register.is_some(),
            }
        }

        /// Handle conditionals with masking: the condition is the mask
        /// selector for a vector blend.
        pub fn vectorize_conditional(&self, condition: &str, true_body: &str, false_body: &str) -> VectorizedCode {
            let code = match self.hardware_width {
                512 => format!("_mm512_mask_blend_pd({}, {}, {})", condition, false_body, true_body),
                256 => format!("_mm256_blendv_pd({}, {}, {})", false_body, true_body, condition),
                _ => format!("_mm_blendv_pd({}, {}, {})", false_body, true_body, condition),
            };
            VectorizedCode {
                code,
                vector_length: self.hardware_width,
                masked: true,
            }
        }

        /// Vector reduction: spill the vector to a partials array, then
        /// fold the lanes horizontally.
        pub fn vector_reduce(&self, op: VectorReduceOp, data: &str) -> String {
            let lanes = self.hardware_width / 64;
            match op {
                VectorReduceOp::Sum => format!(
                    "_mm{}_storeu_pd(partials, {}); double s = 0.0; for (int i = 0; i < {}; i++) s += partials[i];",
                    self.hardware_width, data, lanes
                ),
                VectorReduceOp::Product => format!(
                    "_mm{}_storeu_pd(partials, {}); double s = 1.0; for (int i = 0; i < {}; i++) s *= partials[i];",
                    self.hardware_width, data, lanes
                ),
                VectorReduceOp::Min => format!(
                    "_mm{}_storeu_pd(partials, {}); double s = partials[0]; for (int i = 0; i < {}; i++) s = fmin(s, partials[i]);",
                    self.hardware_width, data, lanes
                ),
                VectorReduceOp::Max => format!(
                    "_mm{}_storeu_pd(partials, {}); double s = partials[0]; for (int i = 0; i < {}; i++) s = fmax(s, partials[i]);",
                    self.hardware_width, data, lanes
                ),
            }
        }

        /// Handle dependence cycles
        pub fn break_cycles(&self, cycles: &[CycleInfo]) -> CycleBreakingResult {
            let mut result = CycleBreakingResult::default();
            for cycle in cycles {
                if cycle.is_anti_dependence {
                    result.strategies.push("fission: split the statements into separate loops".into());
                } else if cycle.multiple_statements {
                    result.strategies.push("operation_granularity: vectorize at expression granularity".into());
                } else if cycle.partial_expression {
                    result.strategies.push("partial_expr_vectorization: vectorize the vectorizable subexpression".into());
                } else {
                    result.strategies.push("strip_mining: strip-mine by the dependence distance".into());
                }
            }
            result
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct VectorizedCode {
        pub code: String,
        pub vector_length: usize,
        pub masked: bool,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub enum VectorReduceOp {
        Sum,
        Product,
        Min,
        Max,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct CycleInfo {
        pub is_anti_dependence: bool,
        pub multiple_statements: bool,
        pub partial_expression: bool,
    }

    #[derive(Debug, Clone, Serialize, Deserialize, Default)]
    pub struct CycleBreakingResult {
        pub strategies: Vec<String>,
    }
}

/// Main entry point for Layer 5. Derives every workload parameter from the
/// loop itself (via `layer3::estimate_features_for_loop`) instead of the
/// hardcoded 1000/1 MiB/512 placeholders this function used to pass.
pub fn spp_layer5_accelerate(
    loop_: &m0::ir::Loop,
    versions: &[Version],
    analysis: &DependenceAnalysis,
    hardware: &crate::layer3::HardwareModel,
) -> (AcceleratedPlan, RuntimeAcceleration) {
    let feats = crate::layer3::estimate_features_for_loop(
        loop_,
        &analysis.edges,
        &analysis.loop_kind,
        &crate::layer2::emit::TransformParams::default(),
        hardware,
    );
    let work = feats.trip_count.saturating_mul(feats.memory_accesses);
    let data_size = feats.working_set_bytes;

    let pf_distance = prefetch::Prefetcher::recommended_distance(feats.element_size);
    let prefetcher = prefetch::Prefetcher {
        distance: pf_distance,
        strategy: prefetch::PrefetchStrategy::NextIterations(pf_distance),
    };

    let mut tiler = tiling::Tiler::new(vec![hardware.cache.l1_size, hardware.cache.l2_size, hardware.cache.l3_size]);
    let num_bases = loop_
        .body
        .iter()
        .map(|a| a.base.as_str())
        .collect::<std::collections::BTreeSet<_>>()
        .len()
        .max(1);
    tiler.compute_tile_sizes(feats.element_size, num_bases, loop_.depth.max(1));

    let gpu_model = gpu_cost_model::GpuCostModel::new();
    let partitioner = cpu_gpu_partition::Partitioner::new(gpu_model.clone());
    let concurrency = concurrency::ConcurrencyEngine::new(hardware.clone());
    let vectorization = vectorization::VectorizationEngine::new(hardware.simd.max_vector_width_bits);

    let read_base = loop_
        .body
        .iter()
        .find(|a| matches!(a.kind, m0::ir::AccessKind::Read))
        .map(|a| a.base.clone())
        .unwrap_or("data".into());

    // One populated IR for the whole plan; every vectorizable version's
    // VectorizedCode is lowered from it.
    let vector_ir = if vectorization.can_vectorize(analysis) {
        populated_vector_ir(loop_, analysis, hardware)
    } else {
        vector_ir::VectorIR::new(hardware.simd.max_vector_width_bits)
    };

    let mut accelerated_versions = Vec::new();

    for v in versions {
        let accelerated = accelerate_version(
            v,
            analysis,
            hardware,
            &concurrency,
            &vectorization,
            &partitioner,
            &tiler,
            &prefetcher,
            work,
            data_size,
            feats.element_size,
            &read_base,
            &vector_ir,
        );
        accelerated_versions.push(accelerated);
    }

    let plan = AcceleratedPlan {
        versions: accelerated_versions,
        vector_ir,
        gpu_model,
    };

    let runtime = RuntimeAcceleration {
        prefetcher,
        tiler,
        partitioner,
        concurrency,
        vectorization,
    };

    (plan, runtime)
}

/// Layer 5's knobs, crossed into Layer 2 as plain data. Layer 2 does not
/// depend on Layer 5 — this function is the boundary: the autotuner passes
/// the result to `emit_candidates_with_advice`, which adds prefetch twins
/// of the parallel candidates and extra tile points, and MEASURES them.
pub fn acceleration_advice(
    loop_: &m0::ir::Loop,
    analysis: &DependenceAnalysis,
    hardware: &crate::layer3::HardwareModel,
) -> crate::layer2::emit::AccelerationAdvice {
    let feats = crate::layer3::estimate_features_for_loop(
        loop_,
        &analysis.edges,
        &analysis.loop_kind,
        &crate::layer2::emit::TransformParams::default(),
        hardware,
    );
    let extra_tile_sizes = if loop_.depth >= 2 {
        let mut tiler = tiling::Tiler::new(vec![hardware.cache.l1_size, hardware.cache.l2_size, hardware.cache.l3_size]);
        let num_bases = loop_
            .body
            .iter()
            .map(|a| a.base.as_str())
            .collect::<std::collections::BTreeSet<_>>()
            .len()
            .max(1);
        tiler.compute_tile_sizes(feats.element_size, num_bases, loop_.depth.max(1));
        tiler.advice_tile_sizes()
    } else {
        vec![]
    };
    crate::layer2::emit::AccelerationAdvice {
        prefetch_distance: Some(prefetch::Prefetcher::recommended_distance(feats.element_size)),
        omp_schedule: None, // the measured protocol default is static; a caller may override
        extra_tile_sizes,
    }
}

/// One Load per read access, one Store per write access; the index
/// expression is rebuilt from the affine coefficients and IV names.
/// A surface expression containing '*' adds an FMul and one containing
/// '+' adds an FAdd — the same op-count heuristic layer 3's
/// `estimate_compute_intensity` uses, so the IR's op mix matches the
/// cost model's intensity estimate.
fn populated_vector_ir(
    loop_: &m0::ir::Loop,
    analysis: &DependenceAnalysis,
    hardware: &crate::layer3::HardwareModel,
) -> vector_ir::VectorIR {
    let _ = analysis; // the caller has already checked `can_vectorize(analysis)`
    let mut ir = vector_ir::VectorIR::new(hardware.simd.max_vector_width_bits);
    let iv_names: Vec<&str> = loop_.ivs.iter().map(|iv| iv.name.as_str()).collect();
    let index_c = |index: &[i64]| -> String {
        let mut terms: Vec<String> = Vec::new();
        for (c, name) in index.iter().zip(iv_names.iter()) {
            match c {
                0 => {}
                1 => terms.push((*name).to_string()),
                c if *c > 0 => terms.push(format!("{} * {}", c, name)),
                c => terms.push(format!("(-{} * {})", -c, name)),
            }
        }
        if terms.is_empty() { "0".to_string() } else { terms.join(" + ") }
    };
    for a in &loop_.body {
        match a.kind {
            m0::ir::AccessKind::Read => ir.add_op(vector_ir::VectorOp::Load {
                dst: format!("v{}", ir.operations.len()),
                base: a.base.clone(),
                offset: index_c(&a.index),
                mask: None,
            }),
            m0::ir::AccessKind::Write => ir.add_op(vector_ir::VectorOp::Store {
                base: a.base.clone(),
                offset: index_c(&a.index),
                src: format!("v{}", ir.operations.len().saturating_sub(1)),
                mask: None,
            }),
        }
        if let Some(expr) = &a.expr {
            if expr.contains('*') {
                ir.add_op(vector_ir::VectorOp::FMul {
                    dst: format!("v{}", ir.operations.len()),
                    src1: format!("v{}", ir.operations.len().saturating_sub(1)),
                    src2: format!("v{}", ir.operations.len().saturating_sub(2).max(0)),
                });
            }
            if expr.contains('+') {
                ir.add_op(vector_ir::VectorOp::FAdd {
                    dst: format!("v{}", ir.operations.len()),
                    src1: format!("v{}", ir.operations.len().saturating_sub(1)),
                    src2: format!("v{}", ir.operations.len().saturating_sub(2).max(0)),
                });
            }
        }
    }
    ir
}

fn accelerate_version(
    version: &Version,
    analysis: &DependenceAnalysis,
    hardware: &crate::layer3::HardwareModel,
    concurrency: &concurrency::ConcurrencyEngine,
    vectorization: &vectorization::VectorizationEngine,
    partitioner: &cpu_gpu_partition::Partitioner,
    tiler: &tiling::Tiler,
    prefetcher: &prefetch::Prefetcher,
    work: usize,
    data_size: usize,
    element_size: usize,
    read_base: &str,
    vector_ir: &vector_ir::VectorIR,
) -> AcceleratedVersion {
    let schedule = concurrency.generate_schedule(concurrency::SchedulePolicy::Static, work);
    let partition = partitioner.partition(work, data_size);
    let can_vectorize = vectorization.can_vectorize(analysis);
    let vectorized_code = if can_vectorize { Some(vectorization.vectorize(vector_ir)) } else { None };
    let sync = concurrency.generate_sync(concurrency::SyncKind::Barrier);
    let reduction_code = concurrency.generate_reduction(concurrency::ReduceOp::Sum, read_base, hardware.cpu.total_logical_cores.max(1));
    let prefetch_code = prefetcher.generate_prefetches(&vec![element_size; 1], read_base, element_size);
    AcceleratedVersion {
        original_version: version.clone(),
        schedule,
        partition,
        vectorized_code,
        sync,
        reduction_code,
        prefetch_code,
        tile_sizes: tiler.tile_sizes.clone(),
    }
}

/// Accelerated execution plan (serializable subset)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AcceleratedPlan {
    pub versions: Vec<AcceleratedVersion>,
    pub vector_ir: vector_ir::VectorIR,
    pub gpu_model: gpu_cost_model::GpuCostModel,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AcceleratedVersion {
    pub original_version: Version,
    pub schedule: concurrency::ScheduleCode,
    pub partition: cpu_gpu_partition::Partition,
    /// The lowered C intrinsics body (plus vector length / masked flag)
    /// produced by the VectorizationEngine from the plan's VectorIR —
    /// `None` when the dependence analysis forbids vectorization.
    pub vectorized_code: Option<vectorization::VectorizedCode>,
    pub sync: concurrency::SyncCode,
    pub reduction_code: String,
    /// Real `__builtin_prefetch` lines for this version's read base.
    pub prefetch_code: Vec<String>,
    /// Cache-hierarchy tile sizes computed for this loop.
    pub tile_sizes: Vec<usize>,
}

/// Runtime acceleration components (not serialized)
pub struct RuntimeAcceleration {
    pub prefetcher: prefetch::Prefetcher,
    pub tiler: tiling::Tiler,
    pub partitioner: cpu_gpu_partition::Partitioner,
    pub concurrency: concurrency::ConcurrencyEngine,
    pub vectorization: vectorization::VectorizationEngine,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vector_ir() {
        let mut ir = vector_ir::VectorIR::new(512);
        ir.add_op(vector_ir::VectorOp::Add { dst: "v1".into(), src1: "v2".into(), src2: "v3".into() });
        assert_eq!(ir.operations.len(), 1);
    }

    #[test]
    fn test_prefetch() {
        let prefetcher = prefetch::Prefetcher::new();
        let prefetches = prefetcher.generate_prefetches(&[1, 2, 3], "base", 64);
        assert_eq!(prefetches.len(), 3);
        assert!(prefetches.iter().all(|p| p.contains("__builtin_prefetch")));
    }

    #[test]
    fn test_tiling() {
        let mut tiler = tiling::Tiler::new(vec![48 * 1024, 1024 * 1024, 32 * 1024 * 1024]);
        let tiles = tiler.compute_tile_sizes(8, 2, 2);
        assert_eq!(tiles.len(), 3);
        assert!(tiles.iter().all(|&t| (16..=4096).contains(&t)));
        assert!(tiles[0] * tiles[0] * 2 * 8 <= 48 * 1024);
    }

    #[test]
    fn test_gpu_cost_model() {
        let model = gpu_cost_model::GpuCostModel::new();
        let offload = model.should_offload(1024 * 1024, 1_000_000);
        let speedup = model.speedup(1024 * 1024, 1_000_000);
        assert!(speedup > 0.0);
    }

    #[test]
    fn test_cpu_gpu_partition() {
        let model = gpu_cost_model::GpuCostModel::new();
        let partitioner = cpu_gpu_partition::Partitioner::new(model);
        let partition = partitioner.partition(10000, 1024 * 1024);
        assert!(partition.cpu_work + partition.gpu_work == 10000);
    }

    #[test]
    fn test_concurrency_schedule() {
        let hw = crate::layer3::HardwareModel::detect();
        let engine = concurrency::ConcurrencyEngine::new(hw);
        let schedule = engine.generate_schedule(concurrency::SchedulePolicy::WorkStealing, 1000);
        assert!(schedule.code.contains("schedule("));
    }

    #[test]
    fn test_vectorization() {
        let hw = crate::layer3::HardwareModel::detect();
        let engine = vectorization::VectorizationEngine::new(hw.simd.max_vector_width_bits);
        let analysis = DependenceAnalysis {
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
        assert!(engine.can_vectorize(&analysis));
    }

    #[test]
    fn test_prefetch_distance_is_one_cache_line() {
        assert_eq!(prefetch::Prefetcher::recommended_distance(8), 8);
        // 4-byte elements: 16 of them fill one 64 B line
        assert_eq!(prefetch::Prefetcher::recommended_distance(4), 16);
    }

    #[test]
    fn test_vector_ir_lowers_to_real_intrinsics() {
        let mut ir = vector_ir::VectorIR::new(256);
        ir.add_op(vector_ir::VectorOp::Load { dst: "v0".into(), base: "a".into(), offset: "i".into(), mask: None });
        ir.add_op(vector_ir::VectorOp::FMul { dst: "v1".into(), src1: "v0".into(), src2: "v0".into() });
        ir.add_op(vector_ir::VectorOp::FAdd { dst: "v2".into(), src1: "v1".into(), src2: "v1".into() });
        ir.add_op(vector_ir::VectorOp::Store { base: "b".into(), offset: "i".into(), src: "v2".into(), mask: None });
        let c = ir.lower_to_c();
        assert!(c.contains("_mm256_loadu_pd"));
        assert!(c.contains("_mm256_mul_pd"));
        assert!(c.contains("_mm256_add_pd"));
        assert!(c.contains("_mm256_storeu_pd"));
        assert!(!c.contains("vectorized("));
    }

    #[test]
    fn test_vectorize_conditional_emits_blend() {
        let engine = vectorization::VectorizationEngine::new(256);
        let code = engine.vectorize_conditional("m", "f", "t");
        assert!(code.code.contains("_mm256_blendv_pd"));
    }

    #[test]
    fn test_generate_reduction_is_a_real_clause() {
        let hw = crate::layer3::HardwareModel::detect();
        let engine = concurrency::ConcurrencyEngine::new(hw);
        let reduction = engine.generate_reduction(concurrency::ReduceOp::Sum, "acc", 4);
        assert!(reduction.contains("#pragma omp parallel for"));
        assert!(reduction.contains("reduction(+:acc)"));
    }

    // ---- Entry-point integration: real loop in, derived parameters out ----

    fn m0_access(kind: m0::ir::AccessKind, base: &str, index: Vec<i64>, offset: i64) -> m0::ir::Access {
        m0::ir::Access {
    array_length: None,
            kind,
            base: base.into(),
            index,
            elem_size: 8,
            offset: m0::ir::OffsetValue::Const(offset),
            expr: None,
            indirect: None,
            guard: None,
            range: None,
            index_kind: m0::ir::IndexKind::Affine,
        }
    }

    fn m0_loop(depth: usize, ivs: Vec<m0::ir::IV>, body: Vec<m0::ir::Access>) -> m0::ir::Loop {
        m0::ir::Loop {
            depth,
            ivs,
            body,
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![],
            stmts: None,
            atomics: vec![],
        }
    }

    /// A Doall analysis with no edges (the `test_vectorization` literal).
    fn doall_analysis() -> DependenceAnalysis {
        DependenceAnalysis {
            loop_hash: "test".into(),
            edges: vec![],
            loop_kind: crate::layer1::types::LoopKind::Doall,
            reductions: vec![],
            recurrences: vec![],
            alias_info: crate::layer1::types::AliasInfo { may_alias: vec![], must_alias: vec![], no_alias: vec![], disjoint_arrays: vec![] },
            effect_summary: crate::layer1::types::EffectSummary { reads: vec![], writes: vec![], allocates: vec![], throws: false, blocks: false, atomic: false, io: false, unknown: false },
            cross_loop_deps: vec![],
            non_affine_deps: vec![],
        }
    }

    fn sample_version() -> Version {
        Version {
            id: "A".into(),
            assumptions_checked: vec![],
            guards: vec![],
            dispatch_cost: 0,
            code: String::new(),
            transformation_sequence: vec![],
            loop_kind: crate::layer1::types::LoopKind::Doall,
        }
    }

    /// `for i in 0..64 { for j in 0..64 { out[i*64+j] = in[i*64+j] } }`
    fn copy2d_loop() -> m0::ir::Loop {
        m0_loop(
            2,
            vec![m0::ir::IV::new("i", 0, 64, 1), m0::ir::IV::new("j", 0, 64, 1)],
            vec![
                m0_access(m0::ir::AccessKind::Write, "out", vec![64, 1], 0),
                m0_access(m0::ir::AccessKind::Read, "in", vec![64, 1], 0),
            ],
        )
    }

    #[test]
    fn test_acceleration_advice() {
        let l = copy2d_loop();
        let hw = crate::layer3::HardwareModel::detect();
        let analysis = doall_analysis();
        let advice = acceleration_advice(&l, &analysis, &hw);
        // 8-byte elements: one 64 B cache line ahead.
        assert_eq!(advice.prefetch_distance, Some(8));
        // Depth-2 loop: the tiler's cache-derived points are advised,
        // clamped into the emitter's sane range.
        assert!(!advice.extra_tile_sizes.is_empty());
        assert!(advice.extra_tile_sizes.iter().all(|&t| (16..=128).contains(&t)));
    }

    #[test]
    fn test_spp_layer5_accelerate_derives_real_params() {
        let l = copy2d_loop();
        let hw = crate::layer3::HardwareModel::detect();
        let analysis = doall_analysis();
        let versions = vec![sample_version()];
        let (plan, runtime) = spp_layer5_accelerate(&l, &versions, &analysis, &hw);

        // work = trip_count(64*64) x accesses(2) — not the old hardcoded 1000.
        assert!(plan.versions[0].partition.cpu_work + plan.versions[0].partition.gpu_work > 0);
        // The plan's vector IR is populated from the loop's accesses.
        assert!(!plan.vector_ir.operations.is_empty());
        // Prefetch distance derives from the 8-byte element size.
        assert_eq!(runtime.prefetcher.distance, 8);
        // Real __builtin_prefetch lines, on the loop's first read base.
        assert!(!plan.versions[0].prefetch_code.is_empty());
        assert!(plan.versions[0].prefetch_code.join("\n").contains("__builtin_prefetch"));
        // Cache-hierarchy tile sizes, not the old empty vec.
        assert!(!plan.versions[0].tile_sizes.is_empty());
    }
}