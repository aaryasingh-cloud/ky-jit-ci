//! SPP Layer 2 — Code Emission for Transformations
//!
//! Emits C code with tiling and SIMD vectorization for target kernels.

use crate::layer1::types::{DependenceAnalysis, LoopKind};
use crate::layer3::{HardwareModel, CostModel, CostFeatures, WorkingSetCategory, StridePattern, AccessPattern, ArithmeticIntensityCategory, DependencyType};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// A compiled kernel ready for execution
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledKernel {
    /// Kernel name (copy, strided_copy, transpose, gemm)
    pub kernel: String,
    /// Unique identifier for this compilation
    pub id: String,
    /// C source code
    pub source: String,
    /// Compiler flags needed
    pub cflags: Vec<String>,
    /// Expected speedup from cost model
    pub predicted_log2_speedup: f64,
    /// Transformation parameters used
    pub tile_size: usize,
    pub simd_width: usize,
    pub thread_count: usize,
}

/// Transform candidate with emitted code
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransformCandidate {
    /// Kind of transformation
    pub kind: TransformKind,
    /// Parameters for the transformation
    pub params: TransformParams,
    /// Emitted compiled kernel
    pub code: CompiledKernel,
}

/// Types of transformations we can emit
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TransformKind {
    /// No transformation (baseline)
    Baseline,
    /// Tiling only
    Tiling,
    /// SIMD vectorization only
    Simd,
    /// Tiling + SIMD
    TiledSimd,
    /// Parallel (OpenMP) only
    Parallel,
    /// Tiling + Parallel
    TiledParallel,
    /// SIMD + Parallel
    SimdParallel,
    /// Full: Tiling + SIMD + Parallel
    Full,
}

/// OpenMP loop scheduling clause, as emitted into `#pragma omp parallel for`.
/// Layer 5's `ConcurrencyEngine` advises which clause to use; `None` keeps
/// the historical default (`static`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OmpSchedule {
    Static,
    Dynamic,
    Guided,
}

impl OmpSchedule {
    /// The clause text (without the `schedule(...)` wrapper).
    pub fn clause(self) -> &'static str {
        match self {
            OmpSchedule::Static => "static",
            OmpSchedule::Dynamic => "dynamic",
            OmpSchedule::Guided => "guided",
        }
    }
}

/// Parameters for transformations
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransformParams {
    pub tile_sizes: Vec<usize>,
    pub simd_width: usize,
    pub thread_count: usize,
    /// Loop level to apply tiling (0 = outermost)
    pub tile_level: usize,
    /// Whether to use OpenMP
    pub use_openmp: bool,
    /// Whether to use SIMD intrinsics (vs auto-vectorization hints)
    pub use_intrinsics: bool,
    /// Software-prefetch distance in elements (`None` = no prefetch code).
    /// Layer 5's `Prefetcher` advises the value; the emitters inject
    /// `__builtin_prefetch` lines into the innermost loop when it is set.
    #[serde(default)]
    pub prefetch_distance: Option<usize>,
    /// OpenMP schedule clause override (`None` = `schedule(static)`).
    #[serde(default)]
    pub omp_schedule: Option<OmpSchedule>,
}

impl Default for TransformParams {
    fn default() -> Self {
        Self {
            tile_sizes: vec![32],
            simd_width: 0,
            thread_count: 1,
            tile_level: 0,
            use_openmp: false,
            use_intrinsics: false,
            prefetch_distance: None,
            omp_schedule: None,
        }
    }
}

/// The `schedule(...)` text for a params set — the one place the clause is
/// chosen, so every parallel emitter agrees.
fn omp_schedule_clause(params: &TransformParams) -> &'static str {
    params
        .omp_schedule
        .map(OmpSchedule::clause)
        .unwrap_or("static")
}

/// `__builtin_prefetch` lines for the innermost loop of a kernel body, or an
/// empty string when no prefetch is advised. One line per array: read arrays
/// get a read-prefetch (`0`), written arrays a write-prefetch (`1`). Each
/// line is guarded so no out-of-bounds address is ever formed — the guard
/// branch is part of the real cost the bench measures.
///
/// `arrays` entries are `(is_write, base, address, bound)`: the emitted line
/// is `if ({address} < {bound}) __builtin_prefetch(&{base}[{address}], rw, 3);`.
///
/// The hardcoded kernels nest their innermost body 12 spaces deep, so that is
/// this wrapper's indent; the generic (m0-derived) threaded forms nest
/// `4 * (depth + 1)` spaces and call [`prefetch_stmts_at_indent`] directly.
fn prefetch_stmts(params: &TransformParams, arrays: &[(bool, &str, String, &str)]) -> String {
    prefetch_stmts_at_indent(params, arrays, "            ")
}

/// The indent-parameterized core of [`prefetch_stmts`]: the same guarded
/// lines at any indent.
fn prefetch_stmts_at_indent(
    params: &TransformParams,
    arrays: &[(bool, &str, String, &str)],
    indent: &str,
) -> String {
    if params.prefetch_distance.is_none() {
        return String::new();
    }
    let mut out = String::new();
    for (is_write, base, addr, bound) in arrays {
        out.push_str(&format!(
            "{pfx}if ({addr} < {bound}) __builtin_prefetch(&{base}[{addr}], {rw}, 3);\n",
            pfx = indent,
            base = base,
            addr = addr,
            bound = bound,
            rw = if *is_write { 1 } else { 0 },
        ));
    }
    out
}

/// Kernel specification for code emission
#[derive(Debug, Clone)]
struct KernelSpec {
    name: String,
    /// Loop nest depth
    depth: usize,
    /// Loop bounds expressions
    bounds: Vec<String>,
    /// Induction variable names
    ivs: Vec<String>,
    /// Body statement (with placeholders for array accesses)
    body_template: String,
    /// Input arrays
    inputs: Vec<ArraySpec>,
    /// Output arrays
    outputs: Vec<ArraySpec>,
    /// Stride pattern for each array access
    pub access_patterns: Vec<AccessPattern>,
    /// True for the generalized (m0-derived) emitter path.
    is_generic: bool,
    /// Per-access metadata for the generic path (empty for hardcoded kernels).
    generic_accesses: Vec<GenericAccess>,
    /// Per-statement bodies for the generic path (empty for hardcoded kernels).
    generic_stmts: Vec<GenericStmt>,
    /// Per-level IV step for the generic path, in IV order (empty for the
    /// hardcoded kernels, whose emitted nests are unit-step by
    /// construction — every consumer defaults a missing entry to 1). The
    /// generic emitters bake the step into the loop increment: an m0 loop
    /// `for (i = 0; i < n; i += 2)` must NOT be lowered to a unit-step nest.
    steps: Vec<i64>,
    /// One C statement per generic body statement, already reconstructed
    /// (e.g. `["a[i] = b[i] + c[i];", "d[i] = a[i] + e[i];"]`). Empty for the
    /// hardcoded kernels, which carry a single `body_template` instead.
    body_stmts: Vec<String>,
}

/// Array specification
#[derive(Debug, Clone)]
pub struct ArraySpec {
    name: String,
    dimensions: Vec<String>,
    element_type: String,
    is_restrict: bool,
}

/// Emit tiled C code for a kernel
pub fn emit_tiled(loop_ir: &LoopIR, tile_size: usize) -> CompiledKernel {
    let params = TransformParams {
        tile_sizes: vec![tile_size],
        simd_width: 0,
        thread_count: 1,
        tile_level: 0,
        use_openmp: false,
        use_intrinsics: false,
        prefetch_distance: None,
        omp_schedule: None,
    };
    emit_kernel(loop_ir, &params, TransformKind::Tiling)
}

/// Emit SIMD vectorized C code for a kernel
pub fn emit_simd(loop_ir: &LoopIR, simd_width: usize) -> CompiledKernel {
    let params = TransformParams {
        tile_sizes: vec![],
        simd_width,
        thread_count: 1,
        tile_level: 0,
        use_openmp: false,
        use_intrinsics: true,
        prefetch_distance: None,
        omp_schedule: None,
    };
    emit_kernel(loop_ir, &params, TransformKind::Simd)
}

/// Layer 5 acceleration advice for the emitter: knobs Layer 5's Prefetcher,
/// Tiler and ConcurrencyEngine compute, consumed here so the emitted
/// candidates carry them into compilation and measurement.
///
/// Layer 2 does not depend on Layer 5 — the advice crosses the boundary as
/// this plain struct, produced by `spp::layer5::acceleration_advice`.
#[derive(Debug, Clone, Default)]
pub struct AccelerationAdvice {
    /// Software-prefetch distance in elements. `Some(d)` adds a prefetch
    /// twin of every parallel/SIMD-parallel candidate with `d`-ahead
    /// `__builtin_prefetch` lines in the innermost loop.
    pub prefetch_distance: Option<usize>,
    /// OpenMP schedule clause for every threaded candidate.
    pub omp_schedule: Option<OmpSchedule>,
    /// Extra tile sizes for the tiling transforms (cache-hierarchy-derived;
    /// deduplicated against the hardcoded 32/64 points).
    pub extra_tile_sizes: Vec<usize>,
}

/// Emit candidates for a loop based on hardware model.
///
/// The catalog is filtered by the loop's classification
/// ([`LoopIR::loop_kind`]): parallel/SIMD kinds are offered only for a
/// `Doall` loop; every other classification gets the sound kinds
/// (`Baseline`, `Tiling`) — see [`kind_sound_for`].
pub fn emit_candidates(loop_ir: &LoopIR, hw: &HardwareModel) -> Vec<TransformCandidate> {
    emit_candidates_with_advice(loop_ir, hw, &AccelerationAdvice::default())
}

/// Emit candidates for a loop based on hardware model and Layer 5 advice.
///
/// The advice adds candidates — it never removes or mutates the default
/// catalog, so the bench's exact `(tile, threads, simd)` matching against
/// the default catalog is unaffected:
/// - `prefetch_distance` adds a prefetch twin for every parallel /
///   SIMD-parallel candidate (same tile/threads/simd, plus the prefetch
///   lines) — the autotuner measures both and the measurement decides;
/// - `omp_schedule` is set on every threaded candidate (the clause is a
///   property of the pragma, not a new candidate);
/// - `extra_tile_sizes` adds Tiling/TiledParallel candidates at those
///   tiles for the kernels whose catalogs include tiling.
///
/// Both the default catalog and the advice-added tuples are filtered by the
/// loop's classification ([`kind_sound_for`]).
pub fn emit_candidates_with_advice(
    loop_ir: &LoopIR,
    hw: &HardwareModel,
    advice: &AccelerationAdvice,
) -> Vec<TransformCandidate> {
    let mut candidates = Vec::new();

    // Determine applicable transformations based on kernel
    let mut applicable = get_applicable_transforms(loop_ir, hw);

    // Layer 5 advice: extra tile points for the tiled kinds.
    if !advice.extra_tile_sizes.is_empty() {
        let wants_tiles = matches!(loop_ir.name.as_str(), "transpose" | "gemm")
            || loop_ir.generic.is_some();
        if wants_tiles {
            for tile in &advice.extra_tile_sizes {
                if *tile >= 8 && *tile <= 256 {
                    applicable.push((TransformKind::Tiling, None, Some(*tile)));
                    if hw.cpu.total_logical_cores > 1 {
                        applicable.push((TransformKind::TiledParallel, None, Some(*tile)));
                    }
                }
            }
        }
    }

    // The advice ADDS kinds, so the soundness-of-offer filter applies to the
    // added tuples too (an advised TiledParallel is as unsound to offer for a
    // Sequential loop as a catalog one).
    retain_sound_kinds(&mut applicable, &loop_ir.loop_kind);

    for (kind, simd_width_opt, tile_opt) in applicable {
        let mut params = params_for_kind(kind, loop_ir, hw, simd_width_opt, tile_opt);
        if params.use_openmp {
            params.omp_schedule = advice.omp_schedule;
        }
        let code = emit_kernel(loop_ir, &params, kind);

        candidates.push(TransformCandidate {
            kind,
            params: params.clone(),
            code,
        });

        // Layer 5 advice: a prefetch twin of every parallel form. The twin
        // shares (tile, threads, simd) with its parent — it is a variant for
        // the autotuner to measure side by side, not a new corpus point.
        if advice.prefetch_distance.is_some()
            && matches!(
                kind,
                TransformKind::Parallel
                    | TransformKind::TiledParallel
                    | TransformKind::SimdParallel
                    | TransformKind::Full
            )
        {
            let mut pf_params = params.clone();
            pf_params.prefetch_distance = advice.prefetch_distance;
            let code = emit_kernel(loop_ir, &pf_params, kind);
            candidates.push(TransformCandidate {
                kind,
                params: pf_params,
                code,
            });
        }
    }

    candidates
}

/// Internal LoopIR for code emission (simplified from m0::Loop)
#[derive(Debug, Clone)]
pub struct LoopIR {
    pub name: String,
    pub depth: usize,
    pub ivs: Vec<IVInfo>,
    pub body: String, // C statement body
    pub arrays: Vec<ArraySpec>,
    /// Generic (m0-derived) metadata for the generalized emitter path.
    /// `None` for the four hardcoded kernels (copy, strided_copy, transpose, gemm).
    pub generic: Option<GenericLoopInfo>,
    /// Layer 1's dependence classification of this loop, attached at
    /// lowering time so the candidate catalog can be filtered by it (see
    /// [`kind_sound_for`]). The catalog is an OFFER — every tuple it
    /// returns is compiled and run as emitted — so a kind whose
    /// transformation reorders or parallelizes iterations may only be
    /// offered for a classification that proves the reordering legal.
    ///
    /// `loop_ir_from_analysis` carries the analysis's own kind; the general
    /// lowering [`loop_ir_from_m0`] sees only an `m0::ir::Loop` (which
    /// carries no classification) and therefore attaches
    /// [`LoopKind::Unknown`] — no classification supplied means "refuse
    /// when uncertain". Callers that HAVE the classification use
    /// [`loop_ir_from_m0_with_kind`].
    pub loop_kind: LoopKind,
}

/// A single memory access in a generic (m0-derived) loop body.
#[derive(Debug, Clone)]
pub struct GenericAccess {
    /// Base array name (e.g. "a").
    pub base: String,
    /// True if this access is a write (the LHS of the assignment).
    pub is_write: bool,
    /// C index expression, e.g. "i", "2 * i", "i * n + j".
    pub index_expr: String,
    /// Coefficient of the innermost IV in this access's index. `1` means the
    /// access advances by exactly one element per innermost-loop step, so the
    /// innermost loop can be SIMD-vectorized (a contiguous `_loadu_pd` per
    /// vector); `0` means the access does not depend on the innermost IV.
    pub innermost_coeff: i64,
    /// True if the access is exactly `base[innermost_iv]` (unit stride, offset
    /// 0, no outer-IV terms) — the strict form the cost model and the
    /// access-pattern summary use.
    pub is_unit_stride: bool,
}

/// Combining operator for a generic statement with two or more reads.
///
/// The m0 `Access` list records *which arrays* a statement touches, not the
/// operator that combines them, so the emitter must pick one. `Add` is the
/// documented default (an axpy-shaped body: `w = r0 + r1 + ...`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenericBinOp {
    /// `w = r0 + r1 + ...`
    Add,
    /// `w = r0 * r1 * ...`
    Mul,
}

impl Default for GenericBinOp {
    fn default() -> Self {
        GenericBinOp::Add
    }
}

/// One assignment statement of a generic loop body: a single write (the LHS)
/// plus the reads that make up its right-hand side.
#[derive(Debug, Clone)]
pub struct GenericStmt {
    /// The written access (LHS).
    pub write: GenericAccess,
    /// The read accesses (RHS), in body order.
    pub reads: Vec<GenericAccess>,
    /// Operator combining the reads.
    pub op: GenericBinOp,
}

/// Maximum number of assignment statements per iteration the generic emitter
/// carries. The roadmap asks for 2-3; the bound keeps emission work finite for
/// pathological bodies and anything larger is rejected with `Err`.
pub const MAX_GENERIC_STMTS: usize = 4;

/// Rich metadata for a generic loop built from an `m0::ir::Loop`.
#[derive(Debug, Clone)]
pub struct GenericLoopInfo {
    /// Per-statement bodies in program order (1..=[`MAX_GENERIC_STMTS`]).
    pub stmts: Vec<GenericStmt>,
    /// Flattened per-access view in body order (each statement's write, then
    /// its reads). Kept as the derived view the SIMD/applicability checks use.
    pub accesses: Vec<GenericAccess>,
    /// Bound parameter names, one per IV (e.g. ["n_i", "n_j"]).
    pub bound_params: Vec<String>,
    /// C element type (e.g. "double").
    pub elem_type: String,
}

impl GenericLoopInfo {
    /// Build from explicit statements; the flattened access view is derived.
    pub fn new(
        stmts: Vec<GenericStmt>,
        bound_params: Vec<String>,
        elem_type: String,
    ) -> Self {
        let mut accesses = Vec::new();
        for s in &stmts {
            accesses.push(s.write.clone());
            for r in &s.reads {
                accesses.push(r.clone());
            }
        }
        Self {
            stmts,
            accesses,
            bound_params,
            elem_type,
        }
    }

    /// Build from a flat access list, grouping it into statements with the
    /// documented heuristic: the list is in program order, so each write starts
    /// a new statement and the reads that follow it (up to the next write) are
    /// that statement's right-hand side. Reads seen before the first write
    /// belong to the first statement (this is what a reduction body looks like:
    /// `s += a[i]` lists the read of `a` and of `s` before the write of `s`).
    pub fn from_accesses(
        accesses: Vec<GenericAccess>,
        bound_params: Vec<String>,
        elem_type: String,
    ) -> Result<Self, String> {
        let stmts = group_generic_stmts(&accesses)?;
        Ok(Self::new(stmts, bound_params, elem_type))
    }
}

/// Group a flat, program-ordered access list into statements (see
/// [`GenericLoopInfo::from_accesses`]). Returns `Err` — never panics — when the
/// list carries no write or more than [`MAX_GENERIC_STMTS`] statements.
pub fn group_generic_stmts(accesses: &[GenericAccess]) -> Result<Vec<GenericStmt>, String> {
    let mut stmts: Vec<GenericStmt> = Vec::new();
    let mut leading_reads: Vec<GenericAccess> = Vec::new();
    for a in accesses {
        if a.is_write {
            let reads = if stmts.is_empty() {
                std::mem::take(&mut leading_reads)
            } else {
                Vec::new()
            };
            stmts.push(GenericStmt {
                write: a.clone(),
                reads,
                op: GenericBinOp::Add,
            });
        } else if let Some(last) = stmts.last_mut() {
            last.reads.push(a.clone());
        } else {
            leading_reads.push(a.clone());
        }
    }
    if stmts.is_empty() {
        return Err("generic body has no write access (not an assignment body)".to_string());
    }
    // A statement that writes an array but reads nothing has a right-hand side
    // the access list does not determine (e.g. `b[i] = 5.0` lists only the
    // write of `b`). Emitting a guessed constant (`= 0`) would be unsound, so
    // such bodies are rejected rather than lowered. This is what makes the
    // two-write/no-read shape an `Err`: multi-statement bodies ARE emitted, but
    // only when every statement's stored value is derivable from its reads.
    if stmts.iter().any(|s| s.reads.is_empty()) {
        return Err(
            "generic statement writes an array with no reads; the stored value is not determined by the access list, so the body cannot be lowered soundly".to_string(),
        );
    }
    if stmts.len() > MAX_GENERIC_STMTS {
        return Err(format!(
            "generic body has {} assignment statements; the generic emitter supports up to {}",
            stmts.len(),
            MAX_GENERIC_STMTS
        ));
    }
    Ok(stmts)
}

#[derive(Debug, Clone)]
pub struct IVInfo {
    pub name: String,
    pub lower: i64,
    pub upper: i64,
    pub step: i64,
}

/// Main kernel emission function
fn emit_kernel(loop_ir: &LoopIR, params: &TransformParams, kind: TransformKind) -> CompiledKernel {
    let spec = kernel_spec(loop_ir);
    let mut source = if spec.is_generic {
        emit_generic(&spec, params, kind)
    } else {
        match kind {
            TransformKind::Baseline => emit_baseline_source(&spec),
            TransformKind::Tiling => emit_tiled_kernel(&spec, params),
            TransformKind::Simd => emit_simd_kernel(&spec, params),
            TransformKind::TiledSimd => emit_tiled_simd_kernel(&spec, params),
            TransformKind::Parallel => emit_parallel_kernel(&spec, params),
            TransformKind::TiledParallel => emit_tiled_parallel_kernel(&spec, params),
            TransformKind::SimdParallel => emit_simd_parallel_kernel(&spec, params),
            TransformKind::Full => emit_full_kernel(&spec, params),
        }
    };

    // Layer 5 advice, applied at one point so every parallel form stays in
    // sync by construction: the emitters all write the historical default
    // `schedule(static)`, and an advised clause replaces it verbatim.
    if let Some(sched) = params.omp_schedule {
        source = source.replace("schedule(static)", &format!("schedule({})", sched.clause()));
    }

    let cflags = compiler_flags(params, hw_for_flags(&spec));
    let predicted_log2_speedup = predict_speedup(&spec, params, kind);

    CompiledKernel {
        kernel: spec.name.clone(),
        id: format!("{}_{}_{}_{}",
            spec.name,
            params.tile_sizes.first().unwrap_or(&0),
            params.simd_width,
            params.thread_count
        ),
        source,
        cflags,
        predicted_log2_speedup,
        tile_size: params.tile_sizes.first().copied().unwrap_or(0),
        simd_width: params.simd_width,
        thread_count: params.thread_count,
    }
}

/// Get kernel specification from LoopIR
fn kernel_spec(loop_ir: &LoopIR) -> KernelSpec {
    match loop_ir.name.as_str() {
        "copy" => KernelSpec {
            name: "copy".into(),
            depth: 1,
            bounds: vec!["n".into()],
            ivs: vec!["i".into()],
            body_template: "b[i] = a[i];".into(),
            inputs: vec![ArraySpec {
                name: "a".into(),
                dimensions: vec!["n".into()],
                element_type: "double".into(),
                is_restrict: true,
            }],
            outputs: vec![ArraySpec {
                name: "b".into(),
                dimensions: vec!["n".into()],
                element_type: "double".into(),
                is_restrict: true,
            }],
            access_patterns: vec![AccessPattern::UnitStride, AccessPattern::UnitStride],
            is_generic: false,
            generic_accesses: vec![],
            generic_stmts: vec![],
            steps: vec![],
            body_stmts: vec![],
        },
        "strided_copy" => KernelSpec {
            name: "strided_copy".into(),
            depth: 1,
            bounds: vec!["n".into()],
            ivs: vec!["i".into()],
            body_template: "b[i] = a[i * stride];".into(),
            inputs: vec![ArraySpec {
                name: "a".into(),
                dimensions: vec!["n * stride".into()],
                element_type: "double".into(),
                is_restrict: true,
            }],
            outputs: vec![ArraySpec {
                name: "b".into(),
                dimensions: vec!["n".into()],
                element_type: "double".into(),
                is_restrict: true,
            }],
            access_patterns: vec![AccessPattern::Strided, AccessPattern::UnitStride],
            is_generic: false,
            generic_accesses: vec![],
            generic_stmts: vec![],
            steps: vec![],
            body_stmts: vec![],
        },
        "transpose" => KernelSpec {
            name: "transpose".into(),
            depth: 2,
            bounds: vec!["rows".into(), "cols".into()],
            ivs: vec!["i".into(), "j".into()],
            body_template: "b[j * rows + i] = a[i * cols + j];".into(),
            inputs: vec![ArraySpec {
                name: "a".into(),
                dimensions: vec!["rows * cols".into()],
                element_type: "double".into(),
                is_restrict: true,
            }],
            outputs: vec![ArraySpec {
                name: "b".into(),
                dimensions: vec!["rows * cols".into()],
                element_type: "double".into(),
                is_restrict: true,
            }],
            access_patterns: vec![AccessPattern::Strided, AccessPattern::Strided],
            is_generic: false,
            generic_accesses: vec![],
            generic_stmts: vec![],
            steps: vec![],
            body_stmts: vec![],
        },
        "gemm" => KernelSpec {
            name: "gemm".into(),
            depth: 3,
            bounds: vec!["M".into(), "N".into(), "K".into()],
            ivs: vec!["i".into(), "j".into(), "k".into()],
            body_template: "sum += A[i*K+k] * B[k*N+j]; C[i*N+j] = sum;".into(),
            inputs: vec![
                ArraySpec { name: "A".into(), dimensions: vec!["M * K".into()], element_type: "double".into(), is_restrict: true },
                ArraySpec { name: "B".into(), dimensions: vec!["K * N".into()], element_type: "double".into(), is_restrict: true },
            ],
            outputs: vec![ArraySpec { name: "C".into(), dimensions: vec!["M * N".into()], element_type: "double".into(), is_restrict: true }],
            access_patterns: vec![AccessPattern::Strided, AccessPattern::Strided, AccessPattern::UnitStride],
            is_generic: false,
            generic_accesses: vec![],
            generic_stmts: vec![],
            steps: vec![],
            body_stmts: vec![],
        },
        _ => build_generic_spec(loop_ir),
    }
}

/// Build a generic KernelSpec from a LoopIR produced by `loop_ir_from_m0`
/// (or any LoopIR carrying a `generic` payload). Never panics: unknown
/// shapes fall back to a best-effort spec derived from the LoopIR fields.
fn build_generic_spec(loop_ir: &LoopIR) -> KernelSpec {
    let ivs: Vec<String> = loop_ir.ivs.iter().map(|iv| iv.name.clone()).collect();

    if let Some(info) = &loop_ir.generic {
        // Outputs (writes) take precedence: a base that is written is emitted
        // as a writable pointer and is not also listed as a const input.
        let mut outputs: Vec<ArraySpec> = Vec::new();
        let mut outputs_seen: Vec<String> = Vec::new();
        for a in info.accesses.iter().filter(|a| a.is_write) {
            if !outputs_seen.contains(&a.base) {
                outputs_seen.push(a.base.clone());
                outputs.push(ArraySpec {
                    name: a.base.clone(),
                    dimensions: vec![],
                    element_type: info.elem_type.clone(),
                    is_restrict: true,
                });
            }
        }
        let mut inputs: Vec<ArraySpec> = Vec::new();
        for a in info.accesses.iter().filter(|a| !a.is_write) {
            if outputs_seen.contains(&a.base) {
                continue; // already an output
            }
            if inputs.iter().any(|i| i.name == a.base) {
                continue;
            }
            inputs.push(ArraySpec {
                name: a.base.clone(),
                dimensions: vec![],
                element_type: info.elem_type.clone(),
                is_restrict: true,
            });
        }
        let access_patterns = info
            .accesses
            .iter()
            .map(|a| if a.is_unit_stride { AccessPattern::UnitStride } else { AccessPattern::Strided })
            .collect();

        return KernelSpec {
            name: loop_ir.name.clone(),
            depth: loop_ir.depth,
            bounds: info.bound_params.clone(),
            ivs,
            body_template: loop_ir.body.clone(),
            inputs,
            outputs,
            access_patterns,
            is_generic: true,
            generic_accesses: info.accesses.clone(),
            generic_stmts: info.stmts.clone(),
            body_stmts: reconstruct_generic_stmts(&info.stmts),
            steps: loop_ir.ivs.iter().map(|iv| iv.step).collect(),
        };
    }

    // Best-effort fallback (no rich metadata): derive from arrays/ivs/body.
    let inputs = loop_ir.arrays.clone();
    KernelSpec {
        name: loop_ir.name.clone(),
        depth: loop_ir.depth,
        bounds: ivs.iter().map(|n| format!("n_{}", n)).collect(),
        ivs,
        body_template: loop_ir.body.clone(),
        inputs,
        outputs: vec![],
        access_patterns: vec![AccessPattern::UnitStride; loop_ir.depth.max(1)],
        is_generic: true,
        generic_accesses: vec![],
        generic_stmts: vec![],
        body_stmts: vec![],
        steps: loop_ir.ivs.iter().map(|iv| iv.step).collect(),
    }
}

/// Emit baseline kernel (no transformations) - kernel function only, no main()
fn emit_baseline_source(spec: &KernelSpec) -> String {
    let mut code = String::new();

    code.push_str("#include <stddef.h>\n\n");

    // Function signature
    code.push_str(&function_signature(spec, false, false, false));
    code.push_str("\n{\n");

    if spec.name == "gemm" {
        // GEMM needs a register accumulator declared at the `j` level. The
        // two-statement body_template (`sum += ...; C[i*N+j] = sum;`) cannot
        // be dropped verbatim into the k loop: `sum` is undeclared there, so
        // the emitted baseline did not compile at all (caught by the
        // all-kernels compile test). Declaring it at the j level also matches
        // the reference kernel in kernels/gemm.c, so the emitted baseline is
        // directly comparable to the harness baseline.
        let m = spec.bounds[0].clone();
        let n = spec.bounds[1].clone();
        let k = spec.bounds[2].clone();
        code.push_str(&format!(
            r#"    for (long i = 0; i < {m}; i++) {{
        for (long j = 0; j < {n}; j++) {{
            double sum = 0.0;
            for (long k = 0; k < {k}; k++) {{
                sum += A[i*{k}+k] * B[k*{n}+j];
            }}
            C[i*{n}+j] = sum;
        }}
    }}
"#
        ));
    } else {
        // Loop nest (baseline: never prefetch — the threaded forms own that)
        emit_loop_nest(&mut code, spec, 0, &[], &[], "");
    }

    code.push_str("}\n");
    code
}

/// Emit tiled kernel
fn emit_tiled_kernel(spec: &KernelSpec, params: &TransformParams) -> String {
    let tile_size = params.tile_sizes.first().copied().unwrap_or(32);
    let mut code = String::new();

    code.push_str("#include <stddef.h>\n\n");
    code.push_str(&function_signature(spec, false, false, false));
    code.push_str("\n{\n");

    match spec.name.as_str() {
        "copy" => {
            let n = spec.bounds[0].clone();
            code.push_str(&format!(
                r#"    for (long ii = 0; ii < {n}; ii += {tile_size}) {{
        long end = ii + {tile_size};
        if (end > {n}) end = {n};
        for (long i = ii; i < end; i++) {{
            b[i] = a[i];
        }}
    }}
"#
            ));
        }
        "strided_copy" => {
            let n = spec.bounds[0].clone();
            code.push_str(&format!(
                r#"    for (long ii = 0; ii < {n}; ii += {tile_size}) {{
        long end = ii + {tile_size};
        if (end > {n}) end = {n};
        for (long i = ii; i < end; i++) {{
            b[i] = a[i * stride];
        }}
    }}
"#
            ));
        }
        "transpose" => {
            let rows = spec.bounds[0].clone();
            let cols = spec.bounds[1].clone();
            code.push_str(&format!(
                r#"    for (long ii = 0; ii < {rows}; ii += {tile_size}) {{
        long i_end = ii + {tile_size};
        if (i_end > {rows}) i_end = {rows};
        for (long jj = 0; jj < {cols}; jj += {tile_size}) {{
            long j_end = jj + {tile_size};
            if (j_end > {cols}) j_end = {cols};
            for (long i = ii; i < i_end; i++) {{
                for (long j = jj; j < j_end; j++) {{
                    b[j * {rows} + i] = a[i * {cols} + j];
                }}
            }}
        }}
    }}
"#
            ));
        }
        "gemm" => {
            let M = spec.bounds[0].clone();
            let N = spec.bounds[1].clone();
            let K = spec.bounds[2].clone();
            code.push_str(&format!(
                r#"    for (long ii = 0; ii < {M}; ii += {tile_size}) {{
        long i_end = ii + {tile_size};
        if (i_end > {M}) i_end = {M};
        for (long jj = 0; jj < {N}; jj += {tile_size}) {{
            long j_end = jj + {tile_size};
            if (j_end > {N}) j_end = {N};
            for (long kk = 0; kk < {K}; kk += {tile_size}) {{
                long k_end = kk + {tile_size};
                if (k_end > {K}) k_end = {K};
                for (long i = ii; i < i_end; i++) {{
                    for (long j = jj; j < j_end; j++) {{
                        double sum = 0.0;
                        for (long k = kk; k < k_end; k++) {{
                            sum += A[i*{K}+k] * B[k*{N}+j];
                        }}
                        C[i*{N}+j] += sum;
                    }}
                }}
            }}
        }}
    }}
"#
            ));
        }
        _ => {}
    }

    code.push_str("}\n");
    code
}

/// Emit the body of a strided-copy SIMD variant.
///
/// A stride-`k` read cannot use contiguous vector loads, so the only
/// vectorization available is a *manual gather*: `simd_factor` scalar loads
/// assembled into one vector with `_mm{ip}_set_pd`, followed by a contiguous
/// vector store. Whether that pays is a measurement question, not a
/// codegen one — which is exactly why it is emitted as a candidate instead of
/// being assumed away (the previous "strided copy gets no SIMD variant" rule
/// left the harness's strided-SIMD sanity check permanently unexercised).
///
/// `tile_size = None` emits the untiled form; `Some(t)` wraps the vector loop
/// in the same tile blocking the other tiled variants use.
fn strided_simd_body(spec: &KernelSpec, simd_width: usize, tile_size: Option<usize>) -> String {
    let n = spec.bounds[0].clone();
    let simd_factor = simd_width / 64; // doubles per vector
    // Intrinsic prefix after `_mm`: 128-bit uses the bare `_mm_` prefix.
    let ip = match simd_width {
        128 => "",
        256 => "256",
        512 => "512",
        // Unsupported width: fall back to the scalar body rather than
        // emitting an empty (no-op) function.
        _ => {
            return format!(
                "    for (long i = 0; i < {n}; i++) {{ b[i] = a[i * stride]; }}\n",
                n = n
            )
        }
    };
    // `_mm_set_pd` takes its lanes high-to-low, so the argument list is the
    // element indices in descending lane order.
    let gather_args: Vec<String> = (0..simd_factor)
        .rev()
        .map(|lane| format!("a[(i + {}) * stride]", lane))
        .collect();
    let gather = gather_args.join(", ");

    let vector_loop = format!(
        r#"    long i = 0;
    for (; i + {simd_factor} - 1 < {n}; i += {simd_factor}) {{
        __m{width}d v = _mm{ip}_set_pd({gather});
        _mm{ip}_storeu_pd(&b[i], v);
    }}
    for (; i < {n}; i++) {{
        b[i] = a[i * stride];
    }}
"#,
        simd_factor = simd_factor,
        n = n,
        width = simd_width,
        ip = ip,
        gather = gather
    );

    match tile_size {
        None => vector_loop,
        Some(tile) => format!(
            r#"    for (long ii = 0; ii < {n}; ii += {tile}) {{
        long end = ii + {tile};
        if (end > {n}) end = {n};
        long i = ii;
        for (; i + {simd_factor} - 1 < end; i += {simd_factor}) {{
            __m{width}d v = _mm{ip}_set_pd({gather});
            _mm{ip}_storeu_pd(&b[i], v);
        }}
        for (; i < end; i++) {{
            b[i] = a[i * stride];
        }}
    }}
"#,
            n = n,
            tile = tile,
            simd_factor = simd_factor,
            width = simd_width,
            ip = ip,
            gather = gather
        ),
    }
}

/// Emit SIMD kernel
fn emit_simd_kernel(spec: &KernelSpec, params: &TransformParams) -> String {
    let simd_width = params.simd_width;
    let simd_factor = simd_width / 64; // double = 64 bits
    let mut code = String::new();

    // Map width to correct intrinsic prefix and type
    let (intrin_prefix, type_name) = match simd_width {
        128 => ("mm", "m128d"),      // SSE2: _mm_loadu_pd, __m128d
        256 => ("mm256", "m256d"),   // AVX: _mm256_loadu_pd, __m256d
        512 => ("mm512", "m512d"),   // AVX-512: _mm512_loadu_pd, __m512d
        _ => return emit_baseline_source(spec), // fallback
    };

    code.push_str("#include <stddef.h>\n");

    // Include appropriate SIMD header
    if simd_width >= 512 {
        code.push_str("#include <immintrin.h>\n");
        code.push_str("#ifndef __AVX512F__\n");
        code.push_str("#error \"AVX-512 not supported\"\n");
        code.push_str("#endif\n\n");
    } else if simd_width >= 256 {
        code.push_str("#include <immintrin.h>\n");
        code.push_str("#ifndef __AVX2__\n");
        code.push_str("#error \"AVX2 not supported\"\n");
        code.push_str("#endif\n\n");
    } else if simd_width >= 128 {
        code.push_str("#include <immintrin.h>\n");
        code.push_str("#ifndef __SSE2__\n");
        code.push_str("#error \"SSE2 not supported\"\n");
        code.push_str("#endif\n\n");
    } else {
        code.push_str("\n");
    }

    code.push_str(&function_signature(spec, false, false, false));
    code.push_str("\n{\n");

    match spec.name.as_str() {
        "copy" => {
            let n = spec.bounds[0].clone();
            // Unrolled by 4 vectors: one load+store pair per vector with the
            // loop overhead amortized over 4*simd_factor elements. The
            // single-vector version measured SLOWER than the scalar
            // baseline (274ns vs 130ns on L1) because per-iteration loop
            // overhead dominated; the unrolled version is the fix, proven
            // by the bench harness.
            let unroll = 4 * simd_factor;
            code.push_str(&format!(
                r#"    long i = 0;
    for (; i + {unroll} - 1 < {n}; i += {unroll}) {{
        __{type_name} v0 = _{prefix}_loadu_pd(&a[i]);
        __{type_name} v1 = _{prefix}_loadu_pd(&a[i + {simd_factor}]);
        __{type_name} v2 = _{prefix}_loadu_pd(&a[i + {two_sf}]);
        __{type_name} v3 = _{prefix}_loadu_pd(&a[i + {three_sf}]);
        _{prefix}_storeu_pd(&b[i], v0);
        _{prefix}_storeu_pd(&b[i + {simd_factor}], v1);
        _{prefix}_storeu_pd(&b[i + {two_sf}], v2);
        _{prefix}_storeu_pd(&b[i + {three_sf}], v3);
    }}
    for (; i + {simd_factor} - 1 < {n}; i += {simd_factor}) {{
        __{type_name} va = _{prefix}_loadu_pd(&a[i]);
        _{prefix}_storeu_pd(&b[i], va);
    }}
    for (; i < {n}; i++) {{
        b[i] = a[i];
    }}
"#, prefix = intrin_prefix, type_name = type_name, unroll = unroll,
    two_sf = 2 * simd_factor, three_sf = 3 * simd_factor)
            );
        }
        "strided_copy" => {
            // A strided read cannot use contiguous vector loads; the SIMD
            // variant is a manual gather (`set_pd` of `simd_factor` strided
            // scalars) plus a contiguous vector store. Emitted so the
            // measurement — not an assumption — decides whether it pays.
            code.push_str(&strided_simd_body(spec, simd_width, None));
        }
        "transpose" => {
            // Transpose - SIMD not directly applicable, use pragma for inner loop
            let rows = spec.bounds[0].clone();
            let cols = spec.bounds[1].clone();
            code.push_str(&format!(
                r#"    for (long i = 0; i < {rows}; i++) {{
        #pragma GCC ivdep
        for (long j = 0; j < {cols}; j++) {{
            b[j * {rows} + i] = a[i * {cols} + j];
        }}
    }}
"#
            ));
        }
        "gemm" => {
            let M = spec.bounds[0].clone();
            let N = spec.bounds[1].clone();
            let K = spec.bounds[2].clone();
            let (intrin_prefix, type_name) = match simd_width {
                128 => ("mm", "m128d"),
                256 => ("mm256", "m256d"),
                512 => ("mm512", "m512d"),
                _ => return emit_baseline_source(spec),
            };
            // Vectorize over j (the contiguous dimension of B and C): the
            // accumulator holds 4 partial dot products, one per j lane, so no
            // horizontal sum is needed. The previous version loaded
            // `&B[k*N+j]` as if it were 4 consecutive k — that vector spans
            // j, not k, so the products (and the whole matmul) were wrong.
            code.push_str(&format!(
                r#"    for (long i = 0; i < {M}; i++) {{
        long j = 0;
        for (; j + {simd_factor} - 1 < {N}; j += {simd_factor}) {{
            __{type_name} acc = _{prefix}_setzero_pd();
            for (long k = 0; k < {K}; k++) {{
                __{type_name} va = _{prefix}_set1_pd(A[i*{K}+k]);
                __{type_name} vb = _{prefix}_loadu_pd(&B[k*{N}+j]);
                acc = _{prefix}_add_pd(acc, _{prefix}_mul_pd(va, vb));
            }}
            _{prefix}_storeu_pd(&C[i*{N}+j], acc);
        }}
        for (; j < {N}; j++) {{
            double sum = 0.0;
            for (long k = 0; k < {K}; k++) {{
                sum += A[i*{K}+k] * B[k*{N}+j];
            }}
            C[i*{N}+j] = sum;
        }}
    }}
"#, prefix = intrin_prefix, type_name = type_name, simd_factor = simd_factor)
            );
        }
        _ => {}
    }

    code.push_str("}\n");
    code
}

/// Emit tiled + SIMD kernel
fn emit_tiled_simd_kernel(spec: &KernelSpec, params: &TransformParams) -> String {
    let tile_size = params.tile_sizes.first().copied().unwrap_or(32);
    let simd_width = params.simd_width;
    let simd_factor = simd_width / 64;
    let (intrin_prefix, type_name) = match simd_width {
        128 => ("mm", "m128d"),
        256 => ("mm256", "m256d"),
        512 => ("mm512", "m512d"),
        _ => return emit_tiled_kernel(spec, params),
    };
    let mut code = String::new();

    code.push_str("#include <stddef.h>\n#include <immintrin.h>\n\n");
    code.push_str(&function_signature(spec, false, false, false));
    code.push_str("\n{\n");

    match spec.name.as_str() {
        "copy" => {
            let n = spec.bounds[0].clone();
            code.push_str(&format!(
                r#"    for (long ii = 0; ii < {n}; ii += {tile_size}) {{
        long end = ii + {tile_size};
        if (end > {n}) end = {n};
        long i = ii;
        for (; i + {simd_factor} - 1 < end; i += {simd_factor}) {{
            __{type_name} va = _{prefix}_loadu_pd(&a[i]);
            _{prefix}_storeu_pd(&b[i], va);
        }}
        for (; i < end; i++) {{
            b[i] = a[i];
        }}
    }}
"#, prefix = intrin_prefix, type_name = type_name, simd_factor = simd_factor)
            );
        }
        "strided_copy" => {
            // Tiling plus the manual-gather SIMD body (see
            // [`strided_simd_body`]): the strided read is still gathered, the
            // store stream is still contiguous, and the tile blocking keeps
            // each thread's output range inside one cache region.
            code.push_str(&strided_simd_body(spec, simd_width, Some(tile_size)));
        }
        "transpose" => {
            let rows = spec.bounds[0].clone();
            let cols = spec.bounds[1].clone();
            code.push_str(&format!(
                r#"    for (long ii = 0; ii < {rows}; ii += {tile_size}) {{
        long i_end = ii + {tile_size};
        if (i_end > {rows}) i_end = {rows};
        for (long jj = 0; jj < {cols}; jj += {tile_size}) {{
            long j_end = jj + {tile_size};
            if (j_end > {cols}) j_end = {cols};
            for (long i = ii; i < i_end; i++) {{
                for (long j = jj; j < j_end; j++) {{
                    b[j * {rows} + i] = a[i * {cols} + j];
                }}
            }}
        }}
    }}
"#
            ));
        }
        "gemm" => {
            let M = spec.bounds[0].clone();
            let N = spec.bounds[1].clone();
            let K = spec.bounds[2].clone();
            let (intrin_prefix, type_name) = match simd_width {
                128 => ("mm", "m128d"),
                256 => ("mm256", "m256d"),
                512 => ("mm512", "m512d"),
                _ => return emit_tiled_kernel(spec, params),
            };
            // Vectorize over j inside each (i, jj) tile: the accumulator holds
            // one partial dot product per j lane, so no horizontal sum is
            // needed. (The previous version loaded `&B[k*N+j]` as a vector
            // over k — that vector spans j, so the products were wrong.)
            code.push_str(&format!(
                r#"    for (long ii = 0; ii < {M}; ii += {tile_size}) {{
        long i_end = ii + {tile_size};
        if (i_end > {M}) i_end = {M};
        for (long jj = 0; jj < {N}; jj += {tile_size}) {{
            long j_end = jj + {tile_size};
            if (j_end > {N}) j_end = {N};
            for (long kk = 0; kk < {K}; kk += {tile_size}) {{
                long k_end = kk + {tile_size};
                if (k_end > {K}) k_end = {K};
                for (long i = ii; i < i_end; i++) {{
                    long j = jj;
                    for (; j + {simd_factor} - 1 < j_end; j += {simd_factor}) {{
                        __{type_name} acc = _{prefix}_setzero_pd();
                        for (long k = kk; k < k_end; k++) {{
                            __{type_name} va = _{prefix}_set1_pd(A[i*{K}+k]);
                            __{type_name} vb = _{prefix}_loadu_pd(&B[k*{N}+j]);
                            acc = _{prefix}_add_pd(acc, _{prefix}_mul_pd(va, vb));
                        }}
                        /* Each kk tile contributes a partial sum: accumulate. */
                        __{type_name} vc = _{prefix}_loadu_pd(&C[i*{N}+j]);
                        _{prefix}_storeu_pd(&C[i*{N}+j], _{prefix}_add_pd(vc, acc));
                    }}
                    for (; j < j_end; j++) {{
                        double sum = 0.0;
                        for (long k = kk; k < k_end; k++) {{
                            sum += A[i*{K}+k] * B[k*{N}+j];
                        }}
                        C[i*{N}+j] += sum;
                    }}
                }}
            }}
        }}
    }}
"#, prefix = intrin_prefix, type_name = type_name, simd_factor = simd_factor)
            );
        }
        _ => {}
    }

    code.push_str("}\n");
    code
}

/// Emit parallel kernel (OpenMP)
fn emit_parallel_kernel(spec: &KernelSpec, params: &TransformParams) -> String {
    let mut code = String::new();
    let threads = params.thread_count;

    code.push_str("#include <stddef.h>\n");
    code.push_str("#include <omp.h>\n\n");
    code.push_str(&function_signature(spec, true, false, false));
    code.push_str("\n{\n");

    match spec.name.as_str() {
        "copy" => {
            let n = spec.bounds[0].clone();
            let pf = prefetch_stmts(params, &[
                (false, "a", format!("i + {}", params.prefetch_distance.unwrap_or(0)), &n),
                (true, "b", format!("i + {}", params.prefetch_distance.unwrap_or(0)), &n),
            ]);
            code.push_str(&format!(
                r#"    #pragma omp parallel for num_threads({threads}) schedule(static)
    for (long i = 0; i < {n}; i++) {{
{pf}        b[i] = a[i];
    }}
"#
            ));
        }
        "strided_copy" => {
            let n = spec.bounds[0].clone();
            let pf = prefetch_stmts(params, &[
                (false, "a", format!("(i + {}) * stride", params.prefetch_distance.unwrap_or(0)), "n * stride"),
                (true, "b", format!("i + {}", params.prefetch_distance.unwrap_or(0)), &n),
            ]);
            code.push_str(&format!(
                r#"    #pragma omp parallel for num_threads({threads}) schedule(static)
    for (long i = 0; i < {n}; i++) {{
{pf}        b[i] = a[i * stride];
    }}
"#
            ));
        }
        "transpose" => {
            let rows = spec.bounds[0].clone();
            let cols = spec.bounds[1].clone();
            let pf = prefetch_stmts(params, &[
                (false, "a", format!("i * {cols} + j + {}", params.prefetch_distance.unwrap_or(0)), "rows * cols"),
                (true, "b", format!("(j + {}) * {rows} + i", params.prefetch_distance.unwrap_or(0)), "rows * cols"),
            ]);
            code.push_str(&format!(
                r#"    #pragma omp parallel for num_threads({threads}) schedule(static) collapse(2)
    for (long i = 0; i < {rows}; i++) {{
        for (long j = 0; j < {cols}; j++) {{
{pf}            b[j * {rows} + i] = a[i * {cols} + j];
        }}
    }}
"#
            ));
        }
        "gemm" => {
            let M = spec.bounds[0].clone();
            let N = spec.bounds[1].clone();
            let K = spec.bounds[2].clone();
            code.push_str(&format!(
                r#"    #pragma omp parallel for num_threads({threads}) schedule(static) collapse(2)
    for (long i = 0; i < {M}; i++) {{
        for (long j = 0; j < {N}; j++) {{
            double sum = 0.0;
            for (long k = 0; k < {K}; k++) {{
                sum += A[i*{K}+k] * B[k*{N}+j];
            }}
            C[i*{N}+j] = sum;
        }}
    }}
"#
            ));
        }
        _ => {}
    }

    code.push_str("}\n");
    code
}

/// Emit tiled + parallel kernel
fn emit_tiled_parallel_kernel(spec: &KernelSpec, params: &TransformParams) -> String {
    let tile_size = params.tile_sizes.first().copied().unwrap_or(32);
    let threads = params.thread_count;
    let mut code = String::new();

    code.push_str("#include <stddef.h>\n");
    code.push_str("#include <omp.h>\n\n");
    code.push_str(&function_signature(spec, true, false, false));
    code.push_str("\n{\n");

    match spec.name.as_str() {
        "copy" => {
            let n = spec.bounds[0].clone();
            code.push_str(&format!(
                r#"    #pragma omp parallel for num_threads({threads}) schedule(static)
    for (long ii = 0; ii < {n}; ii += {tile_size}) {{
        long end = ii + {tile_size};
        if (end > {n}) end = {n};
        for (long i = ii; i < end; i++) {{
            b[i] = a[i];
        }}
    }}
"#
            ));
        }
        "strided_copy" => {
            let n = spec.bounds[0].clone();
            code.push_str(&format!(
                r#"    #pragma omp parallel for num_threads({threads}) schedule(static)
    for (long ii = 0; ii < {n}; ii += {tile_size}) {{
        long end = ii + {tile_size};
        if (end > {n}) end = {n};
        for (long i = ii; i < end; i++) {{
            b[i] = a[i * stride];
        }}
    }}
"#
            ));
        }
        "transpose" => {
            let rows = spec.bounds[0].clone();
            let cols = spec.bounds[1].clone();
            let pf = prefetch_stmts(params, &[
                (false, "a", format!("i * {cols} + j + {}", params.prefetch_distance.unwrap_or(0)), "rows * cols"),
                (true, "b", format!("(j + {}) * {rows} + i", params.prefetch_distance.unwrap_or(0)), "rows * cols"),
            ]);
            code.push_str(&format!(
                r#"    #pragma omp parallel for num_threads({threads}) schedule(static)
    for (long ii = 0; ii < {rows}; ii += {tile_size}) {{
        long i_end = ii + {tile_size};
        if (i_end > {rows}) i_end = {rows};
        for (long jj = 0; jj < {cols}; jj += {tile_size}) {{
            long j_end = jj + {tile_size};
            if (j_end > {cols}) j_end = {cols};
            for (long i = ii; i < i_end; i++) {{
                for (long j = jj; j < j_end; j++) {{
{pf}                    b[j * {rows} + i] = a[i * {cols} + j];
                }}
            }}
        }}
    }}
"#
            ));
        }
        "gemm" => {
            let M = spec.bounds[0].clone();
            let N = spec.bounds[1].clone();
            let K = spec.bounds[2].clone();
            code.push_str(&format!(
                r#"    #pragma omp parallel for num_threads({threads}) schedule(static)
    for (long ii = 0; ii < {M}; ii += {tile_size}) {{
        long i_end = ii + {tile_size};
        if (i_end > {M}) i_end = {M};
        for (long jj = 0; jj < {N}; jj += {tile_size}) {{
            long j_end = jj + {tile_size};
            if (j_end > {N}) j_end = {N};
            for (long kk = 0; kk < {K}; kk += {tile_size}) {{
                long k_end = kk + {tile_size};
                if (k_end > {K}) k_end = {K};
                for (long i = ii; i < i_end; i++) {{
                    for (long j = jj; j < j_end; j++) {{
                        double sum = 0.0;
                        for (long k = kk; k < k_end; k++) {{
                            sum += A[i*{K}+k] * B[k*{N}+j];
                        }}
                        C[i*{N}+j] += sum;
                    }}
                }}
            }}
        }}
    }}
"#
            ));
        }
        _ => {}
    }

    code.push_str("}\n");
    code
}

/// Emit SIMD + parallel kernel
fn emit_simd_parallel_kernel(spec: &KernelSpec, params: &TransformParams) -> String {
    let simd_width = params.simd_width;
    let simd_factor = simd_width / 64;
    let threads = params.thread_count;
    // Intrinsic prefix after `_mm`: 128-bit uses the bare `_mm_` prefix.
    let ip = match simd_width {
        128 => "",
        256 => "256",
        512 => "512",
        _ => "",
    };
    let mut code = String::new();

    code.push_str("#include <stddef.h>\n");
    code.push_str("#include <immintrin.h>\n");
    code.push_str("#include <omp.h>\n\n");
    code.push_str(&function_signature(spec, true, false, true));
    code.push_str("\n{\n");

    match spec.name.as_str() {
        "strided_copy" => {
            // A strided read cannot be vectorized; the parallel-for is blocked
            // so each thread owns a contiguous output range.
            let n = spec.bounds[0].clone();
            let chunk = 8192;
            code.push_str(&format!(
                r#"    #pragma omp parallel for num_threads({threads}) schedule(static)
    for (long blk = 0; blk < {n}; blk += {chunk}) {{
        long end = blk + {chunk};
        if (end > {n}) end = {n};
        for (long i = blk; i < end; i++) {{
            b[i] = a[i * stride];
        }}
    }}
"#, chunk = chunk)
            );
        }
        "transpose" => {
            let rows = spec.bounds[0].clone();
            let cols = spec.bounds[1].clone();
            code.push_str(&format!(
                r#"    #pragma omp parallel for num_threads({threads}) schedule(static)
    for (long i = 0; i < {rows}; i++) {{
        for (long j = 0; j < {cols}; j++) {{
            b[j * {rows} + i] = a[i * {cols} + j];
        }}
    }}
"#
            ));
        }
        "copy" => {
            let n = spec.bounds[0].clone();
            // Blocked parallel-for: each chunk is a straight SIMD loop over
            // a contiguous range. The previous strided iteration (one
            // vector per OMP iteration, with a bounds branch) measured
            // ~8x SLOWER than baseline (43µs vs 5µs on L2) — the stride-4
            // distribution made threads interleave writes across the same
            // cache lines. Contiguous chunks fix the coherency traffic.
            let chunk = 8192;
            let pf = prefetch_stmts(params, &[
                (false, "a", format!("i + {}", params.prefetch_distance.unwrap_or(0)), "end"),
                (true, "b", format!("i + {}", params.prefetch_distance.unwrap_or(0)), "end"),
            ]);
            code.push_str(&format!(
                r#"    #pragma omp parallel for num_threads({threads}) schedule(static)
    for (long blk = 0; blk < {n}; blk += {chunk}) {{
        long end = blk + {chunk};
        if (end > {n}) end = {n};
        long i = blk;
        for (; i + {simd_factor} - 1 < end; i += {simd_factor}) {{
{pf}            __m{width}d va = _mm{ip}_loadu_pd(&a[i]);
            _mm{ip}_storeu_pd(&b[i], va);
        }}
        for (; i < end; i++) {{
            b[i] = a[i];
        }}
    }}
"#, width = simd_width, ip = ip, chunk = chunk)
            );
        }
        "gemm" => {
            let M = spec.bounds[0].clone();
            let N = spec.bounds[1].clone();
            let K = spec.bounds[2].clone();
            // Vectorize over j (the contiguous dimension of B and C) with a
            // broadcast of A[i*K+k]: one accumulator lane per j, no horizontal
            // sum. The previous version loaded `&B[k*N+j]` as a vector over k
            // — that vector spans j, so the products were wrong.
            code.push_str(&format!(
                r#"    #pragma omp parallel for num_threads({threads}) schedule(static)
    for (long i = 0; i < {M}; i++) {{
        long j = 0;
        for (; j + {simd_factor} - 1 < {N}; j += {simd_factor}) {{
            __m{width}d acc = _mm{ip}_setzero_pd();
            for (long k = 0; k < {K}; k++) {{
                __m{width}d va = _mm{ip}_set1_pd(A[i*{K}+k]);
                __m{width}d vb = _mm{ip}_loadu_pd(&B[k*{N}+j]);
                acc = _mm{ip}_add_pd(acc, _mm{ip}_mul_pd(va, vb));
            }}
            _mm{ip}_storeu_pd(&C[i*{N}+j], acc);
        }}
        for (; j < {N}; j++) {{
            double sum = 0.0;
            for (long k = 0; k < {K}; k++) {{
                sum += A[i*{K}+k] * B[k*{N}+j];
            }}
            C[i*{N}+j] = sum;
        }}
    }}
"#, width = simd_width, ip = ip)
            );
        }
        _ => {}
    }

    code.push_str("}\n");
    code
}

/// Emit full kernel (tiled + SIMD + parallel)
fn emit_full_kernel(spec: &KernelSpec, params: &TransformParams) -> String {
    let tile_size = params.tile_sizes.first().copied().unwrap_or(32);
    let simd_width = params.simd_width;
    let simd_factor = simd_width / 64;
    let threads = params.thread_count;
    let mut code = String::new();

    code.push_str("#include <stddef.h>\n");
    code.push_str("#include <immintrin.h>\n");
    code.push_str("#include <omp.h>\n\n");
    code.push_str(&function_signature(spec, true, true, true));
    code.push_str("\n{\n");

    // Intrinsic prefix after `_mm`: 128-bit uses the bare `_mm_` prefix.
    let ip = match simd_width {
        128 => "",
        256 => "256",
        512 => "512",
        _ => "",
    };

    match spec.name.as_str() {
        "copy" => {
            let n = spec.bounds[0].clone();
            code.push_str(&format!(
                r#"    #pragma omp parallel for num_threads({threads}) schedule(static)
    for (long ii = 0; ii < {n}; ii += {tile_size}) {{
        long end = ii + {tile_size};
        if (end > {n}) end = {n};
        long i = ii;
        for (; i + {simd_factor} - 1 < end; i += {simd_factor}) {{
            __m{width}d va = _mm{ip}_loadu_pd(&a[i]);
            _mm{ip}_storeu_pd(&b[i], va);
        }}
        for (; i < end; i++) {{
            b[i] = a[i];
        }}
    }}
"#, width = simd_width, ip = ip)
            );
        }
        "strided_copy" => {
            let n = spec.bounds[0].clone();
            code.push_str(&format!(
                r#"    #pragma omp parallel for num_threads({threads}) schedule(static)
    for (long ii = 0; ii < {n}; ii += {tile_size}) {{
        long end = ii + {tile_size};
        if (end > {n}) end = {n};
        for (long i = ii; i < end; i++) {{
            b[i] = a[i * stride];
        }}
    }}
"#
            ));
        }
        "gemm" => {
            let M = spec.bounds[0].clone();
            let N = spec.bounds[1].clone();
            let K = spec.bounds[2].clone();
            // Vectorize over j inside each (i, jj) tile with a broadcast of
            // A[i*K+k]: one accumulator lane per j, no horizontal sum. (The
            // previous version loaded `&B[k*N+j]` as a vector over k — that
            // vector spans j, so the products were wrong.)
            code.push_str(&format!(
                r#"    #pragma omp parallel for num_threads({threads}) schedule(static)
    for (long ii = 0; ii < {M}; ii += {tile_size}) {{
        long i_end = ii + {tile_size};
        if (i_end > {M}) i_end = {M};
        for (long jj = 0; jj < {N}; jj += {tile_size}) {{
            long j_end = jj + {tile_size};
            if (j_end > {N}) j_end = {N};
            for (long kk = 0; kk < {K}; kk += {tile_size}) {{
                long k_end = kk + {tile_size};
                if (k_end > {K}) k_end = {K};
                for (long i = ii; i < i_end; i++) {{
                    long j = jj;
                    for (; j + {simd_factor} - 1 < j_end; j += {simd_factor}) {{
                        __m{width}d acc = _mm{ip}_setzero_pd();
                        for (long k = kk; k < k_end; k++) {{
                            __m{width}d va = _mm{ip}_set1_pd(A[i*{K}+k]);
                            __m{width}d vb = _mm{ip}_loadu_pd(&B[k*{N}+j]);
                            acc = _mm{ip}_add_pd(acc, _mm{ip}_mul_pd(va, vb));
                        }}
                        /* Each kk tile contributes a partial sum: accumulate. */
                        __m{width}d vc = _mm{ip}_loadu_pd(&C[i*{N}+j]);
                        _mm{ip}_storeu_pd(&C[i*{N}+j], _mm{ip}_add_pd(vc, acc));
                    }}
                    for (; j < j_end; j++) {{
                        double sum = 0.0;
                        for (long k = kk; k < k_end; k++) {{
                            sum += A[i*{K}+k] * B[k*{N}+j];
                        }}
                        C[i*{N}+j] += sum;
                    }}
                }}
            }}
        }}
    }}
"#, width = simd_width, ip = ip)
            );
        }
        "transpose" => {
            let rows = spec.bounds[0].clone();
            let cols = spec.bounds[1].clone();
            let pf = prefetch_stmts(params, &[
                (false, "a", format!("i * {cols} + j + {}", params.prefetch_distance.unwrap_or(0)), "rows * cols"),
                (true, "b", format!("(j + {}) * {rows} + i", params.prefetch_distance.unwrap_or(0)), "rows * cols"),
            ]);
            code.push_str(&format!(
                r#"    #pragma omp parallel for num_threads({threads}) schedule(static)
    for (long ii = 0; ii < {rows}; ii += {tile_size}) {{
        long i_end = ii + {tile_size};
        if (i_end > {rows}) i_end = {rows};
        for (long jj = 0; jj < {cols}; jj += {tile_size}) {{
            long j_end = jj + {tile_size};
            if (j_end > {cols}) j_end = {cols};
            for (long i = ii; i < i_end; i++) {{
                for (long j = jj; j < j_end; j++) {{
{pf}                    b[j * {rows} + i] = a[i * {cols} + j];
                }}
            }}
        }}
    }}
"#
            ));
        }
        _ => {}
    }

    code.push_str("}\n");
    code
}

/// Emit a generic (m0-derived) kernel for the given transform kind.
/// Software prefetch (`params.prefetch_distance`) is injected for
/// unit-innermost-stride accesses in the threaded generic forms
/// ([`emit_generic_parallel`], [`emit_generic_tiled_parallel`],
/// [`emit_generic_simd_parallel`], [`emit_generic_full`]); the serial
/// generic forms and non-unit-stride accesses emit none. The combined
/// kinds degrade to the closest simpler form whenever their vector
/// preconditions (unit innermost stride, supported width, >1 thread) do
/// not hold — a gather is never guessed.
fn emit_generic(spec: &KernelSpec, params: &TransformParams, kind: TransformKind) -> String {
    match kind {
        TransformKind::Baseline => emit_baseline_source(spec),
        TransformKind::Tiling => emit_generic_tiled(spec, params),
        TransformKind::Simd => emit_generic_simd(spec, params),
        TransformKind::TiledSimd => emit_generic_tiled_simd(spec, params),
        TransformKind::Parallel => emit_generic_parallel(spec, params),
        TransformKind::TiledParallel => emit_generic_tiled_parallel(spec, params),
        TransformKind::SimdParallel => emit_generic_simd_parallel(spec, params),
        TransformKind::Full => emit_generic_full(spec, params),
    }
}

const GENERIC_TILE_VARS: [&str; 4] = ["ii", "jj", "kk", "ll"];

/// The per-level IV step from a spec. A missing entry (the hardcoded
/// kernels) or a non-positive value (only reachable from a hand-built
/// LoopIR — the lowering rejects it) defaults to 1: emitting `iv += 0`
/// would be a non-terminating loop, so it is never emitted.
fn spec_step(spec: &KernelSpec, level: usize) -> i64 {
    spec.steps.get(level).copied().unwrap_or(1).max(1)
}

/// The loop-increment text for one nest level: `iv++` for the unit step
/// (the historical text every existing emission and test pins), `iv += s`
/// for a stepped IV.
fn step_incr(iv: &str, step: i64) -> String {
    if step <= 1 {
        format!("{}++", iv)
    } else {
        format!("{} += {}", iv, step)
    }
}

/// Tile-loop variable name for a nest level. The first four levels use the
/// conventional ii/jj/kk/ll; deeper levels fall back to `t<level>` so a
/// hand-built LoopIR with depth > 4 degrades instead of panicking.
fn generic_tile_var(level: usize) -> String {
    match GENERIC_TILE_VARS.get(level) {
        Some(v) => (*v).to_string(),
        None => format!("t{}", level),
    }
}

/// Recursively emit a tiled loop nest for a generic kernel: at every level a
/// tile loop (`ii`, `jj`, ...) strides the IV's bound by `tile_size`, clamps the
/// last partial tile, and runs the original IV over the tile. This is the
/// standard blocked nest for 1-D through 4-D affine loops. `prefetch` — the
/// guarded `__builtin_prefetch` lines for the innermost body, empty when none
/// are advised — is emitted inside the innermost IV loop, and only when the
/// nest is complete (`level == spec.depth`); a truncated nest has no
/// innermost loop to place the lines in.
fn emit_generic_tiled_nest(
    code: &mut String,
    spec: &KernelSpec,
    level: usize,
    tile_size: usize,
    prefetch: &str,
) {
    // The level guard also covers ivs/bounds running short, so a malformed
    // LoopIR emits the body instead of indexing out of bounds.
    if level >= spec.depth || level >= spec.ivs.len() || level >= spec.bounds.len() {
        if level == spec.depth && !prefetch.is_empty() {
            code.push_str(prefetch);
        }
        emit_generic_body(code, spec, &"    ".repeat(level + 1));
        return;
    }
    let iv = &spec.ivs[level];
    let bound = &spec.bounds[level];
    let tv = generic_tile_var(level);
    let ind = "    ".repeat(level + 1);
    // A stepped IV is tiled by ITERATIONS: the tile loop strides
    // `tile_size * step` and the element loop steps by `step`, so the tiles
    // still partition the IV's domain exactly. The unit-step text is
    // preserved verbatim (existing emissions and tests pin it).
    let step = spec_step(spec, level);
    let (tile_incr, tend_init, elem_incr) = if step == 1 {
        (
            format!("{} += {}", tv, tile_size),
            format!("{} + {}", tv, tile_size),
            format!("{}++", iv),
        )
    } else {
        let tstride = tile_size as i64 * step;
        (
            format!("{} += {}", tv, tstride),
            format!("{} + {}", tv, tstride),
            step_incr(iv, step),
        )
    };
    code.push_str(&format!("{ind}for (long {tv} = 0; {tv} < {bound}; {tile_incr}) {{\n"));
    code.push_str(&format!("{ind}    long {iv}_tend = {tend_init};\n"));
    code.push_str(&format!("{ind}    if ({iv}_tend > {bound}) {iv}_tend = {bound};\n"));
    code.push_str(&format!("{ind}    for (long {iv} = {tv}; {iv} < {iv}_tend; {elem_incr}) {{\n"));
    emit_generic_tiled_nest(code, spec, level + 1, tile_size, prefetch);
    code.push_str(&format!("{ind}    }}\n"));
    code.push_str(&format!("{ind}}}\n"));
}

fn emit_generic_tiled(spec: &KernelSpec, params: &TransformParams) -> String {
    let tile_size = params.tile_sizes.first().copied().unwrap_or(32).max(1);
    let mut code = String::new();
    code.push_str("#include <stddef.h>\n\n");
    code.push_str(&function_signature(spec, false, false, false));
    code.push_str("\n{\n");
    emit_generic_tiled_nest(&mut code, spec, 0, tile_size, "");
    code.push_str("}\n");
    code
}

fn emit_generic_parallel(spec: &KernelSpec, params: &TransformParams) -> String {
    let threads = params.thread_count.max(1);
    let mut code = String::new();
    if threads > 1 {
        code.push_str("#include <stddef.h>\n#include <omp.h>\n\n");
    } else {
        // A 1-thread "parallel" candidate must not require -fopenmp to link.
        code.push_str("#include <stddef.h>\n\n");
    }
    code.push_str(&function_signature(spec, threads > 1, false, false));
    code.push_str("\n{\n");
    if threads > 1 {
        code.push_str(&format!(
            "    #pragma omp parallel for num_threads({}) schedule(static)\n",
            threads
        ));
    }
    // Prefetch lines sit inside the innermost loop, guarded by its bound as
    // emitted (`spec.bounds[depth - 1]`).
    let prefetch = if spec.depth >= 1 && spec.bounds.len() >= spec.depth {
        generic_prefetch_stmts(
            spec,
            params,
            &spec.bounds[spec.depth - 1],
            &"    ".repeat(spec.depth + 1),
        )
    } else {
        String::new()
    };
    emit_loop_nest(&mut code, spec, 0, &[], &[], &prefetch);
    code.push_str("}\n");
    code
}

fn emit_generic_tiled_parallel(spec: &KernelSpec, params: &TransformParams) -> String {
    let tile_size = params.tile_sizes.first().copied().unwrap_or(32).max(1);
    let threads = params.thread_count.max(1);
    let mut code = String::new();
    if threads > 1 {
        code.push_str("#include <stddef.h>\n#include <omp.h>\n\n");
    } else {
        code.push_str("#include <stddef.h>\n\n");
    }
    code.push_str(&function_signature(spec, threads > 1, false, false));
    code.push_str("\n{\n");
    if threads > 1 {
        code.push_str(&format!(
            "    #pragma omp parallel for num_threads({}) schedule(static)\n",
            threads
        ));
    }
    // Prefetch lines sit inside the innermost IV loop, guarded by its bound
    // as emitted (`{innermost_iv}_tend`, the clamped tile end).
    let prefetch = if spec.depth >= 1 && spec.ivs.len() >= spec.depth {
        generic_prefetch_stmts(
            spec,
            params,
            &format!("{}_tend", spec.ivs[spec.depth - 1]),
            &"    ".repeat(spec.depth + 1),
        )
    } else {
        String::new()
    };
    emit_generic_tiled_nest(&mut code, spec, 0, tile_size, &prefetch);
    code.push_str("}\n");
    code
}

/// Guarded `__builtin_prefetch` lines for the innermost loop of a generic
/// threaded body: one per access whose innermost-IV coefficient is exactly 1,
/// addressed `{index_expr} + d` and guarded by `bound` — the innermost loop's
/// upper-bound expression as emitted. Accesses with a non-unit innermost
/// coefficient get no line: advancing a non-unit-stride C expression by d is
/// not string-safe — left to the hardware prefetcher, never guessed.
fn generic_prefetch_stmts(
    spec: &KernelSpec,
    params: &TransformParams,
    bound: &str,
    indent: &str,
) -> String {
    let d = match params.prefetch_distance {
        Some(d) => d,
        None => return String::new(),
    };
    let mut arrays: Vec<(bool, &str, String, &str)> = Vec::new();
    for a in &spec.generic_accesses {
        if a.innermost_coeff != 1 {
            // Advancing a non-unit-stride C expression by d is not
            // string-safe — left to the hardware prefetcher, never guessed.
            continue;
        }
        arrays.push((a.is_write, a.base.as_str(), format!("{} + {}", a.index_expr, d), bound));
    }
    prefetch_stmts_at_indent(params, &arrays, indent)
}

/// True if every access is `base[innermost_iv]` (unit stride, offset 0).
fn generic_all_unit_stride(spec: &KernelSpec) -> bool {
    !spec.generic_accesses.is_empty() && spec.generic_accesses.iter().all(|a| a.is_unit_stride)
}

/// True if every access advances by one element per innermost-loop step
/// (innermost-IV coefficient 1) — the condition under which the innermost loop
/// can be SIMD-vectorized. Unlike [`generic_all_unit_stride`] this permits
/// outer-IV terms and a constant offset, so a 2-D row access such as
/// `base[64*i + j]` (unit stride in `j`) qualifies.
///
/// The condition is PER-ACCESS, not per-body-count: a body with any number of
/// accesses qualifies as long as every one of them is unit-stride affine on
/// the innermost IV (zlib's inftrees offs loop — read `offs[i+1]`, write
/// `offs[i+2]`, read `count[i+1]` — is exactly that shape). Exactly one
/// non-unit coefficient refuses the whole body: a strided access has no
/// contiguous vector load, and a gather is never guessed.
fn generic_innermost_all_unit_stride(spec: &KernelSpec) -> bool {
    !spec.generic_accesses.is_empty()
        && spec_step(spec, spec.depth.saturating_sub(1)) == 1
        && spec.generic_accesses.iter().all(|a| a.innermost_coeff == 1)
}

/// The element-type-specific intrinsic set for one (C element type, SIMD
/// width) pair.
///
/// The generic SIMD path used to hardcode the packed-DOUBLE family
/// (`_mm256_loadu_pd`, `__m256d`) and `simd_factor = simd_width / 64` for
/// every element size. That is only correct for 8-byte elements: for 4-byte
/// elements it is numerically wrong (a double add over float bits), and for
/// 1/2-byte elements each vector step reads and writes `simd_width / 8`
/// bytes while the IV advances by `simd_width / 64` ELEMENTS — past the end
/// of the buffer (ASAN heap-buffer-overflow for `char`, heap corruption for
/// `float`). Both real-program studies hit it: `docs/rlv/zlib.md` §8.1
/// (zlib's `Bytef` copies) and `docs/rlv/khash.md` §4.1 (klib khash's
/// `khint32_t` axpy). Everything the vectorized body needs now travels in
/// this struct, selected per element type.
#[derive(Debug, Clone, Copy)]
struct GenericSimdIntrinsics {
    /// Vector C type: `__m128d`, `__m256`, `__m256i`, ...
    vec_type: &'static str,
    /// Elements per vector — the SIMD factor. Always
    /// `simd_width / (elem_size * 8)`, so one vector step touches exactly
    /// `simd_width / 8` bytes and advances the IV by that many elements.
    lanes: usize,
    /// Unaligned load intrinsic.
    load: &'static str,
    /// Unaligned store intrinsic.
    store: &'static str,
    /// Vector add intrinsic — `None` when no vector add exists for this
    /// element width (there is no 8-bit vector multiply at any width, and
    /// the 512-bit integer adds need AVX-512BW, which the emitted
    /// `__AVX512F__` guard does not cover).
    add: Option<&'static str>,
    /// Vector multiply intrinsic — `None` under the same rule.
    mul: Option<&'static str>,
    /// Zero-vector intrinsic.
    setzero: &'static str,
    /// True when load/store take an integer vector pointer, so the element
    /// pointer needs an explicit cast (the `_pd` / `_ps` families take the
    /// element pointer type directly).
    int_ptr: bool,
}

/// The sound intrinsic set for a (C element type, SIMD width in bits) pair,
/// or `None` when the pair cannot be emitted at all (an unsupported width,
/// or an element type the generic path does not lower).
///
/// The support matrix — element size x width -> intrinsics:
///
/// | elem type | 128 | 256 | 512 |
/// |---|---|---|---|
/// | `double` (8 B) | `_pd`, 2 lanes | `_pd`, 4 | `_pd`, 8 |
/// | `float` (4 B) | `_ps`, 4 lanes | `_ps`, 8 | `_ps`, 16 |
/// | `short` (2 B) | `si128`+`epi16`, 8 | `si256`+`epi16`, 16 | load/store only, 32 |
/// | `char` (1 B) | `si128`+`epi8`, 16 | `si256`+`epi8`, 32 | load/store only, 64 |
///
/// 8- and 4-byte elements have a full floating-point family at every width.
/// 1/2-byte elements use the type-agnostic integer load/store plus the
/// matching integer arithmetic: `_mm256_add_epi8` is a per-lane mod-256 add,
/// exactly C's `char + char` truncation, and `_mm256_mullo_epi16` is C's
/// `short * short`. No 8-bit vector multiply exists at any width, and the
/// 512-bit integer adds/multiplies require AVX-512BW while the emitted
/// guard only checks `__AVX512F__` — so those combinations carry `None`
/// for the arithmetic and [`generic_simd_plan`] refuses a body that needs
/// it. A pure copy (one read, no operator) still vectorizes at 512 for
/// every element size, because `_mm512_loadu_si512` / `_mm512_storeu_si512`
/// are AVX-512F — that is the form zlib's byte-copy loops need.
fn generic_simd_intrinsics(simd_width: usize, elem_type: &str) -> Option<GenericSimdIntrinsics> {
    match (elem_type, simd_width) {
        // 8-byte elements: the packed-double family (the historical emission).
        ("double", 128) => Some(GenericSimdIntrinsics {
            vec_type: "__m128d",
            lanes: 2,
            load: "_mm_loadu_pd",
            store: "_mm_storeu_pd",
            add: Some("_mm_add_pd"),
            mul: Some("_mm_mul_pd"),
            setzero: "_mm_setzero_pd",
            int_ptr: false,
        }),
        ("double", 256) => Some(GenericSimdIntrinsics {
            vec_type: "__m256d",
            lanes: 4,
            load: "_mm256_loadu_pd",
            store: "_mm256_storeu_pd",
            add: Some("_mm256_add_pd"),
            mul: Some("_mm256_mul_pd"),
            setzero: "_mm256_setzero_pd",
            int_ptr: false,
        }),
        ("double", 512) => Some(GenericSimdIntrinsics {
            vec_type: "__m512d",
            lanes: 8,
            load: "_mm512_loadu_pd",
            store: "_mm512_storeu_pd",
            add: Some("_mm512_add_pd"),
            mul: Some("_mm512_mul_pd"),
            setzero: "_mm512_setzero_pd",
            int_ptr: false,
        }),
        // 4-byte elements: the packed-single family.
        ("float", 128) => Some(GenericSimdIntrinsics {
            vec_type: "__m128",
            lanes: 4,
            load: "_mm_loadu_ps",
            store: "_mm_storeu_ps",
            add: Some("_mm_add_ps"),
            mul: Some("_mm_mul_ps"),
            setzero: "_mm_setzero_ps",
            int_ptr: false,
        }),
        ("float", 256) => Some(GenericSimdIntrinsics {
            vec_type: "__m256",
            lanes: 8,
            load: "_mm256_loadu_ps",
            store: "_mm256_storeu_ps",
            add: Some("_mm256_add_ps"),
            mul: Some("_mm256_mul_ps"),
            setzero: "_mm256_setzero_ps",
            int_ptr: false,
        }),
        ("float", 512) => Some(GenericSimdIntrinsics {
            vec_type: "__m512",
            lanes: 16,
            load: "_mm512_loadu_ps",
            store: "_mm512_storeu_ps",
            add: Some("_mm512_add_ps"),
            mul: Some("_mm512_mul_ps"),
            setzero: "_mm512_setzero_ps",
            int_ptr: false,
        }),
        // 2-byte elements: integer load/store + epi16 arithmetic (SSE2/AVX2).
        ("short", 128) => Some(GenericSimdIntrinsics {
            vec_type: "__m128i",
            lanes: 8,
            load: "_mm_loadu_si128",
            store: "_mm_storeu_si128",
            add: Some("_mm_add_epi16"),
            mul: Some("_mm_mullo_epi16"),
            setzero: "_mm_setzero_si128",
            int_ptr: true,
        }),
        ("short", 256) => Some(GenericSimdIntrinsics {
            vec_type: "__m256i",
            lanes: 16,
            load: "_mm256_loadu_si256",
            store: "_mm256_storeu_si256",
            add: Some("_mm256_add_epi16"),
            mul: Some("_mm256_mullo_epi16"),
            setzero: "_mm256_setzero_si256",
            int_ptr: true,
        }),
        // 512-bit short: AVX-512F load/store only (the epi16 arithmetic
        // needs AVX-512BW), so a copy vectorizes and an add/mul body is
        // refused by the plan.
        ("short", 512) => Some(GenericSimdIntrinsics {
            vec_type: "__m512i",
            lanes: 32,
            load: "_mm512_loadu_si512",
            store: "_mm512_storeu_si512",
            add: None,
            mul: None,
            setzero: "_mm512_setzero_si512",
            int_ptr: true,
        }),
        // 1-byte elements: integer load/store + epi8 add (SSE2/AVX2). No
        // 8-bit vector multiply exists at any width.
        ("char", 128) => Some(GenericSimdIntrinsics {
            vec_type: "__m128i",
            lanes: 16,
            load: "_mm_loadu_si128",
            store: "_mm_storeu_si128",
            add: Some("_mm_add_epi8"),
            mul: None,
            setzero: "_mm_setzero_si128",
            int_ptr: true,
        }),
        ("char", 256) => Some(GenericSimdIntrinsics {
            vec_type: "__m256i",
            lanes: 32,
            load: "_mm256_loadu_si256",
            store: "_mm256_storeu_si256",
            add: Some("_mm256_add_epi8"),
            mul: None,
            setzero: "_mm256_setzero_si256",
            int_ptr: true,
        }),
        // 512-bit char: AVX-512F load/store only (epi8 needs AVX-512BW).
        ("char", 512) => Some(GenericSimdIntrinsics {
            vec_type: "__m512i",
            lanes: 64,
            load: "_mm512_loadu_si512",
            store: "_mm512_storeu_si512",
            add: None,
            mul: None,
            setzero: "_mm512_setzero_si512",
            int_ptr: true,
        }),
        _ => None,
    }
}

/// The C element type of a generic spec's arrays. Every array of a lowered
/// generic loop shares one element type (the lowering assigns it from the
/// loop's `elem_size`), so the first array's type is the body's type; a
/// degenerate spec with no arrays defaults to the historical `double`.
fn generic_elem_type(spec: &KernelSpec) -> &str {
    spec.inputs
        .first()
        .or_else(|| spec.outputs.first())
        .map(|a| a.element_type.as_str())
        .unwrap_or("double")
}

/// The sound SIMD plan for a generic spec at `simd_width`: the
/// element-type-correct intrinsic set (whose `lanes` field is the SIMD
/// factor), or `None` when this spec cannot be vectorized soundly at that
/// width — an empty body, a non-unit innermost stride, an unsupported
/// (element type, width) pair, or a statement whose combining operator has
/// no vector intrinsic for the element width. Refusing is always sound;
/// emitting wrong code is not (a gather is never guessed).
fn generic_simd_plan(spec: &KernelSpec, simd_width: usize) -> Option<GenericSimdIntrinsics> {
    if spec.generic_stmts.is_empty() || !generic_innermost_all_unit_stride(spec) {
        return None;
    }
    let intrin = generic_simd_intrinsics(simd_width, generic_elem_type(spec))?;
    for stmt in &spec.generic_stmts {
        // The operator is only emitted for a statement with 2+ reads: a
        // single-read statement is a copy, and a no-read statement stores
        // the zero vector.
        if stmt.reads.len() >= 2 {
            let have = match stmt.op {
                GenericBinOp::Add => intrin.add,
                GenericBinOp::Mul => intrin.mul,
            };
            if have.is_none() {
                return None;
            }
        }
    }
    Some(intrin)
}

/// Emit the SIMD availability guards for a width (AVX-512 / AVX2 / SSE2).
fn push_generic_simd_guards(code: &mut String, simd_width: usize) {
    if simd_width >= 512 {
        code.push_str("#ifndef __AVX512F__\n#error \"AVX-512 not supported\"\n#endif\n\n");
    } else if simd_width >= 256 {
        code.push_str("#ifndef __AVX2__\n#error \"AVX2 not supported\"\n#endif\n\n");
    } else {
        code.push_str("#ifndef __SSE2__\n#error \"SSE2 not supported\"\n#endif\n\n");
    }
}

/// Emit the vectorized body: one brace block per statement, in program order,
/// at `indent`. Each statement loads its reads with the element-type-correct
/// unaligned load over the innermost IV, combines them with its operator,
/// and stores the result. Because the innermost coefficient is 1, consecutive
/// innermost iterations touch consecutive memory. Inter-statement ordering is
/// preserved: statement N's store is emitted before statement N+1's load of
/// the same array, so a statement that reads what an earlier one wrote sees
/// the stored value (the lanes never interact). The per-statement braces keep
/// the temporaries (`v0`, `vacc`) scoped so a multi-statement body does not
/// redeclare them.
///
/// `intrin` comes from [`generic_simd_plan`], which has already verified that
/// every 2+-read statement's operator has a vector intrinsic at this element
/// width — so the `expect` below documents an invariant enforced one call
/// away, never a guess.
fn emit_generic_vectorized_body(
    code: &mut String,
    spec: &KernelSpec,
    indent: &str,
    intrin: &GenericSimdIntrinsics,
) {
    for stmt in &spec.generic_stmts {
        code.push_str(&format!("{}{{\n", indent));
        for (ri, r) in stmt.reads.iter().enumerate() {
            let addr = if intrin.int_ptr {
                format!(
                    "(const {vt} *)&{rb}[{ie}]",
                    vt = intrin.vec_type,
                    rb = r.base,
                    ie = r.index_expr
                )
            } else {
                format!("&{}[{}]", r.base, r.index_expr)
            };
            code.push_str(&format!(
                "{}    {vt} v{ri} = {ld}({addr});\n",
                indent,
                vt = intrin.vec_type,
                ri = ri,
                ld = intrin.load,
                addr = addr
            ));
        }
        let value = if stmt.reads.is_empty() {
            format!("{}()", intrin.setzero)
        } else if stmt.reads.len() == 1 {
            "v0".to_string()
        } else {
            let combine = match stmt.op {
                GenericBinOp::Add => intrin.add,
                GenericBinOp::Mul => intrin.mul,
            };
            let combine = combine.expect("plan guarantees the operator intrinsic exists");
            code.push_str(&format!(
                "{}    {vt} vacc = v0;\n",
                indent,
                vt = intrin.vec_type
            ));
            for ri in 1..stmt.reads.len() {
                code.push_str(&format!(
                    "{}    vacc = {combine}(vacc, v{ri});\n",
                    indent,
                    combine = combine,
                    ri = ri
                ));
            }
            "vacc".to_string()
        };
        let waddr = if intrin.int_ptr {
            format!(
                "({vt} *)&{wb}[{ie}]",
                vt = intrin.vec_type,
                wb = stmt.write.base,
                ie = stmt.write.index_expr
            )
        } else {
            format!("&{}[{}]", stmt.write.base, stmt.write.index_expr)
        };
        code.push_str(&format!(
            "{}    {st}({waddr}, {value});\n",
            indent,
            st = intrin.store,
            waddr = waddr,
            value = value
        ));
        code.push_str(&format!("{}}}\n", indent));
    }
}

/// Emit a SIMD-vectorized generic kernel. The innermost loop is vectorized
/// when every access is unit stride in the innermost IV; the outer loops stay
/// scalar and a scalar tail handles the remainder. Anything not
/// innermost-unit-stride falls back to the scalar baseline. This is the
/// "simd innermost" arm of the generic path for 1-D through 4-D nests.
///
/// Every statement of the body is vectorized in program order inside one
/// vector iteration. That is safe precisely because unit stride in the
/// innermost IV means each access advances by one element per step: a
/// statement that reads an array an earlier statement wrote in the same
/// iteration reads the value that statement just stored (the store is emitted
/// before the load), and lanes never interact.
fn emit_generic_simd(spec: &KernelSpec, params: &TransformParams) -> String {
    let intrin = match generic_simd_plan(spec, params.simd_width) {
        Some(i) => i,
        None => return emit_baseline_source(spec),
    };
    let simd_factor = intrin.lanes;
    let depth = spec.depth.min(spec.ivs.len()).min(spec.bounds.len()).max(1);

    let mut code = String::new();
    code.push_str("#include <stddef.h>\n#include <immintrin.h>\n");
    push_generic_simd_guards(&mut code, params.simd_width);
    code.push_str(&function_signature(spec, false, false, false));
    code.push_str("\n{\n");

    // Outer loops (all but the innermost) stay scalar.
    for level in 0..depth - 1 {
        let iv = &spec.ivs[level];
        let bound = &spec.bounds[level];
        let incr = step_incr(iv, spec_step(spec, level));
        code.push_str(&format!(
            "{}for (long {} = 0; {} < {}; {}) {{\n",
            "    ".repeat(level + 1),
            iv,
            iv,
            bound,
            incr
        ));
    }

    let ind = "    ".repeat(depth);
    let iv = &spec.ivs[depth - 1];
    let bound = &spec.bounds[depth - 1];
    code.push_str(&format!("{ind}long {iv} = 0;\n"));
    code.push_str(&format!(
        "{ind}for (; {iv} + {simd_factor} - 1 < {bound}; {iv} += {simd_factor}) {{\n"
    ));
    emit_generic_vectorized_body(&mut code, spec, &format!("{}    ", ind), &intrin);
    code.push_str(&format!("{ind}}}\n"));
    code.push_str(&format!("{ind}for (; {iv} < {bound}; {iv}++) {{\n"));
    emit_generic_body(&mut code, spec, &format!("{}    ", ind));
    code.push_str(&format!("{ind}}}\n"));

    for level in (0..depth - 1).rev() {
        code.push_str(&format!("{}}}\n", "    ".repeat(level + 1)));
    }
    code.push_str("}\n");
    code
}

/// Emit a tiled + SIMD generic kernel: outer tile loops (ii, jj, ...) at every
/// level with the innermost element loop vectorized (plus a scalar tail).
/// Degrades to the plain tiled kernel when the body is not innermost-unit
/// stride or the SIMD width is unsupported.
fn emit_generic_tiled_simd(spec: &KernelSpec, params: &TransformParams) -> String {
    let tile_size = params.tile_sizes.first().copied().unwrap_or(32).max(1);
    let simd_width = params.simd_width;
    let intrin = match generic_simd_plan(spec, simd_width) {
        Some(i) => i,
        None => return emit_generic_tiled(spec, params),
    };

    let mut code = String::new();
    code.push_str("#include <stddef.h>\n#include <immintrin.h>\n");
    push_generic_simd_guards(&mut code, simd_width);
    code.push_str(&function_signature(spec, false, false, false));
    code.push_str("\n{\n");
    emit_generic_tiled_simd_nest(&mut code, spec, 0, tile_size, &intrin, "");
    code.push_str("}\n");
    code
}

/// Emit a SIMD + parallel generic kernel. Depth-1 nests use the blocked
/// form the hardcoded copy kernel uses (`#pragma omp parallel for` over
/// contiguous blocks, a vector loop plus a scalar tail per block — each
/// thread owns a contiguous output range so writes never straddle
/// threads' cache lines). Deeper nests parallelize the OUTERMOST IV only
/// and vectorize the innermost: `collapse` is not legal on these
/// imperfect nests. Non-unit innermost strides (or an unsupported width,
/// or a single thread) degrade to the plain parallel form — a gather is
/// never guessed.
fn emit_generic_simd_parallel(spec: &KernelSpec, params: &TransformParams) -> String {
    let threads = params.thread_count.max(1);
    let intrin = match generic_simd_plan(spec, params.simd_width) {
        Some(i) => i,
        None => return emit_generic_parallel(spec, params),
    };
    if threads <= 1 {
        return emit_generic_parallel(spec, params);
    }
    let simd_factor = intrin.lanes;
    let depth = spec.depth.min(spec.ivs.len()).min(spec.bounds.len()).max(1);

    let mut code = String::new();
    code.push_str("#include <stddef.h>\n#include <immintrin.h>\n#include <omp.h>\n");
    push_generic_simd_guards(&mut code, params.simd_width);
    code.push_str(&function_signature(spec, true, false, false));
    code.push_str("\n{\n");
    code.push_str(&format!(
        "    #pragma omp parallel for num_threads({}) schedule(static)\n",
        threads
    ));

    if depth == 1 {
        // Blocked form: each thread owns a contiguous range.
        let iv = &spec.ivs[0];
        let bound = &spec.bounds[0];
        let chunk = 8192;
        let prefetch = generic_prefetch_stmts(spec, params, "end", &"    ".repeat(3));
        code.push_str(&format!(
            "    for (long blk = 0; blk < {bound}; blk += {chunk}) {{\n"
        ));
        code.push_str("        long end = blk + 8192;\n");
        code.push_str(&format!("        if (end > {bound}) end = {bound};\n"));
        code.push_str(&format!("        long {iv} = blk;\n"));
        code.push_str(&format!(
            "        for (; {iv} + {simd_factor} - 1 < end; {iv} += {simd_factor}) {{\n"
        ));
        if !prefetch.is_empty() {
            code.push_str(&prefetch);
        }
        emit_generic_vectorized_body(&mut code, spec, "            ", &intrin);
        code.push_str("        }\n");
        code.push_str(&format!("        for (; {iv} < end; {iv}++) {{\n"));
        emit_generic_body(&mut code, spec, "            ");
        code.push_str("        }\n");
        code.push_str("    }\n");
    } else {
        // Parallelize the outermost IV; scalar middle loops; vectorized
        // innermost + tail.
        let outer_iv = &spec.ivs[0];
        let outer_bound = &spec.bounds[0];
        let outer_incr = step_incr(outer_iv, spec_step(spec, 0));
        code.push_str(&format!(
            "    for (long {outer_iv} = 0; {outer_iv} < {outer_bound}; {outer_incr}) {{\n"
        ));
        for level in 1..depth - 1 {
            let iv = &spec.ivs[level];
            let bound = &spec.bounds[level];
            let incr = step_incr(iv, spec_step(spec, level));
            code.push_str(&format!(
                "{}for (long {} = 0; {} < {}; {}) {{\n",
                "    ".repeat(level + 1),
                iv,
                iv,
                bound,
                incr
            ));
        }
        let ind = "    ".repeat(depth);
        let iv = &spec.ivs[depth - 1];
        let bound = &spec.bounds[depth - 1];
        let prefetch = generic_prefetch_stmts(spec, params, bound, &format!("{}    ", ind));
        code.push_str(&format!("{ind}long {iv} = 0;\n"));
        code.push_str(&format!(
            "{ind}for (; {iv} + {simd_factor} - 1 < {bound}; {iv} += {simd_factor}) {{\n"
        ));
        if !prefetch.is_empty() {
            code.push_str(&prefetch);
        }
        emit_generic_vectorized_body(&mut code, spec, &format!("{}    ", ind), &intrin);
        code.push_str(&format!("{ind}}}\n"));
        code.push_str(&format!("{ind}for (; {iv} < {bound}; {iv}++) {{\n"));
        emit_generic_body(&mut code, spec, &format!("{}    ", ind));
        code.push_str(&format!("{ind}}}\n"));
        for level in (1..depth - 1).rev() {
            code.push_str(&format!("{}}}\n", "    ".repeat(level + 1)));
        }
        code.push_str("    }\n");
    }

    code.push_str("}\n");
    code
}

/// Emit a Full (tiled + SIMD + parallel) generic kernel: the outermost
/// TILE loop carries the OpenMP pragma, the remaining levels run the
/// tiled nest of [`emit_generic_tiled_simd_nest`] with the vectorized
/// innermost. Degrades to the plain tiled-parallel form under the same
/// conditions as [`emit_generic_simd_parallel`].
fn emit_generic_full(spec: &KernelSpec, params: &TransformParams) -> String {
    let tile_size = params.tile_sizes.first().copied().unwrap_or(32).max(1);
    let threads = params.thread_count.max(1);
    let intrin = match generic_simd_plan(spec, params.simd_width) {
        Some(i) => i,
        None => return emit_generic_tiled_parallel(spec, params),
    };
    if threads <= 1 {
        return emit_generic_tiled_parallel(spec, params);
    }
    let simd_factor = intrin.lanes;
    let depth = spec.depth.min(spec.ivs.len()).min(spec.bounds.len()).max(1);

    let mut code = String::new();
    code.push_str("#include <stddef.h>\n#include <immintrin.h>\n#include <omp.h>\n");
    push_generic_simd_guards(&mut code, params.simd_width);
    code.push_str(&function_signature(spec, true, false, false));
    code.push_str("\n{\n");
    code.push_str(&format!(
        "    #pragma omp parallel for num_threads({}) schedule(static)\n",
        threads
    ));

    // Outermost tile loop (parallel); prefetch lines are guarded by the
    // innermost IV's clamped tile end, matching the tiled-parallel form.
    let prefetch = if depth >= 1 && spec.ivs.len() >= depth {
        generic_prefetch_stmts(
            spec,
            params,
            &format!("{}_tend", spec.ivs[depth - 1]),
            &"    ".repeat(depth + 2),
        )
    } else {
        String::new()
    };
    let outer_iv = &spec.ivs[0];
    let outer_bound = &spec.bounds[0];
    let tv = generic_tile_var(0);
    // The outermost tile loop strides tile_size * outer_step (see
    // emit_generic_tiled_nest); the unit-step text is preserved verbatim.
    let outer_step = spec_step(spec, 0);
    let (outer_tile_incr, outer_tend_init, outer_elem_incr) = if outer_step == 1 {
        (
            format!("{} += {}", tv, tile_size),
            format!("{} + {}", tv, tile_size),
            format!("{}++", outer_iv),
        )
    } else {
        let tstride = tile_size as i64 * outer_step;
        (
            format!("{} += {}", tv, tstride),
            format!("{} + {}", tv, tstride),
            step_incr(outer_iv, outer_step),
        )
    };
    code.push_str(&format!(
        "    for (long {tv} = 0; {tv} < {outer_bound}; {outer_tile_incr}) {{\n"
    ));
    code.push_str(&format!("        long {outer_iv}_tend = {outer_tend_init};\n"));
    code.push_str(&format!("        if ({outer_iv}_tend > {outer_bound}) {outer_iv}_tend = {outer_bound};\n"));
    if depth == 1 {
        // The outermost tile loop IS the innermost level: the vector
        // element loop + scalar tail sit directly inside it.
        let iv = &spec.ivs[0];
        code.push_str(&format!("        long {iv} = {tv};\n"));
        code.push_str(&format!(
            "        for (; {iv} + {simd_factor} - 1 < {iv}_tend; {iv} += {simd_factor}) {{\n"
        ));
        if !prefetch.is_empty() {
            code.push_str(&prefetch);
        }
        emit_generic_vectorized_body(&mut code, spec, "            ", &intrin);
        code.push_str("        }\n");
        code.push_str(&format!("        for (; {iv} < {iv}_tend; {iv}++) {{\n"));
        emit_generic_body(&mut code, spec, "            ");
        code.push_str("        }\n");
    } else {
        code.push_str(&format!("        for (long {outer_iv} = {tv}; {outer_iv} < {outer_iv}_tend; {outer_elem_incr}) {{\n"));
        // The remaining levels: the standard tiled nest with a vectorized
        // innermost (level 1 onward).
        emit_generic_tiled_simd_nest(&mut code, spec, 1, tile_size, &intrin, &prefetch);
        code.push_str("        }\n");
    }
    code.push_str("    }\n");
    code.push_str("}\n");
    code
}

/// Recursive helper for [`emit_generic_tiled_simd`]: at every level a tile loop
/// strides the IV's bound by `tile_size` and clamps the last partial tile; the
/// innermost level's element loop is vectorized, outer levels are scalar.
/// `intrin` — the element-type-correct intrinsic set from
/// [`generic_simd_plan`] — carries the SIMD factor (`lanes`) and the
/// load/store/arithmetic names. `prefetch` — guarded `__builtin_prefetch`
/// lines for the vector body, empty when none are advised — is emitted at the
/// top of the innermost vector loop.
fn emit_generic_tiled_simd_nest(
    code: &mut String,
    spec: &KernelSpec,
    level: usize,
    tile_size: usize,
    intrin: &GenericSimdIntrinsics,
    prefetch: &str,
) {
    let simd_factor = intrin.lanes;
    let depth = spec.depth.min(spec.ivs.len()).min(spec.bounds.len());
    if level >= depth {
        emit_generic_body(code, spec, &"    ".repeat(level + 1));
        return;
    }
    let iv = &spec.ivs[level];
    let bound = &spec.bounds[level];
    let tv = generic_tile_var(level);
    let ind = "    ".repeat(level + 1);
    // Stepped IVs tile by iterations (see emit_generic_tiled_nest); the
    // innermost level's step is 1 whenever this nest is reached with SIMD
    // (the eligibility gate refuses a stepped innermost IV), so the
    // vectorized element loop keeps its unit stride.
    let step = spec_step(spec, level);
    let (tile_incr, tend_init, elem_incr) = if step == 1 {
        (
            format!("{} += {}", tv, tile_size),
            format!("{} + {}", tv, tile_size),
            format!("{}++", iv),
        )
    } else {
        let tstride = tile_size as i64 * step;
        (
            format!("{} += {}", tv, tstride),
            format!("{} + {}", tv, tstride),
            step_incr(iv, step),
        )
    };
    code.push_str(&format!("{ind}for (long {tv} = 0; {tv} < {bound}; {tile_incr}) {{\n"));
    code.push_str(&format!("{ind}    long {iv}_tend = {tend_init};\n"));
    code.push_str(&format!("{ind}    if ({iv}_tend > {bound}) {iv}_tend = {bound};\n"));
    if level + 1 == depth {
        // Innermost element loop: vectorized body + scalar tail.
        code.push_str(&format!("{ind}    long {iv} = {tv};\n"));
        code.push_str(&format!(
            "{ind}    for (; {iv} + {simd_factor} - 1 < {iv}_tend; {iv} += {simd_factor}) {{\n"
        ));
        if !prefetch.is_empty() {
            code.push_str(prefetch);
        }
        emit_generic_vectorized_body(code, spec, &format!("{}        ", ind), intrin);
        code.push_str(&format!("{ind}    }}\n"));
        code.push_str(&format!("{ind}    for (; {iv} < {iv}_tend; {iv}++) {{\n"));
        emit_generic_body(code, spec, &format!("{}        ", ind));
        code.push_str(&format!("{ind}    }}\n"));
    } else {
        code.push_str(&format!("{ind}    for (long {iv} = {tv}; {iv} < {iv}_tend; {elem_incr}) {{\n"));
        emit_generic_tiled_simd_nest(code, spec, level + 1, tile_size, intrin, prefetch);
        code.push_str(&format!("{ind}    }}\n"));
    }
    code.push_str(&format!("{ind}}}\n"));
}

/// Generate function signature
fn function_signature(spec: &KernelSpec, with_openmp: bool, with_simd: bool, with_intrinsics: bool) -> String {
    let mut params = Vec::new();

    for input in &spec.inputs {
        let restrict = if input.is_restrict { "restrict" } else { "" };
        params.push(format!("const {} *{} {}", input.element_type, restrict, input.name));
    }
    for output in &spec.outputs {
        let restrict = if output.is_restrict { "restrict" } else { "" };
        params.push(format!("{} *{} {}", output.element_type, restrict, output.name));
    }

    // Add loop bound parameters
    match spec.name.as_str() {
        "copy" | "strided_copy" => {
            params.push("long n".into());
            if spec.name == "strided_copy" {
                params.push("long stride".into());
            }
        }
        "transpose" => {
            params.push("long rows".into());
            params.push("long cols".into());
        }
        "gemm" => {
            params.push("long M".into());
            params.push("long N".into());
            params.push("long K".into());
        }
        _ => {
            // Generic (m0-derived) kernel: one bound parameter per IV.
            for b in &spec.bounds {
                params.push(format!("long {}", b));
            }
        }
    }

    format!("void kernel_{}({})", spec.name, params.join(", "))
}

/// Emit loop nest recursively. `prefetch` — the guarded `__builtin_prefetch`
/// lines for the innermost body, empty when none are advised — is emitted
/// inside the innermost loop, and only when the nest is complete
/// (`level == spec.depth`); a truncated nest has no innermost loop to place
/// the lines in.
fn emit_loop_nest(
    code: &mut String,
    spec: &KernelSpec,
    level: usize,
    ivs_outer: &[String],
    bounds_outer: &[String],
    prefetch: &str,
) {
    if level >= spec.depth || level >= spec.ivs.len() || level >= spec.bounds.len() {
        // Emit body (one line per statement for generic bodies)
        if level == spec.depth && !prefetch.is_empty() {
            code.push_str(prefetch);
        }
        emit_generic_body(code, spec, &"    ".repeat(level + 1));
        return;
    }

    let iv = &spec.ivs[level];
    let bound = &spec.bounds[level];
    let incr = step_incr(iv, spec_step(spec, level));

    code.push_str(&format!("{}for (long {} = 0; {} < {}; {}) {{\n", "    ".repeat(level + 1), iv, iv, bound, incr));
    emit_loop_nest(code, spec, level + 1, ivs_outer, bounds_outer, prefetch);
    code.push_str(&format!("{}}}\n", "    ".repeat(level + 1)));
}

/// Compiler flags for given parameters
fn compiler_flags(params: &TransformParams, hw: &HardwareModel) -> Vec<String> {
    let mut flags = vec!["-O2".into(), "-march=native".into(), "-std=c11".into()];

    if params.thread_count > 1 {
        flags.push("-fopenmp".into());
    }

    if params.simd_width >= 512 && hw.simd.avx512 {
        flags.push("-mavx512f".into());
    } else if params.simd_width >= 256 && hw.simd.avx2 {
        flags.push("-mavx2".into());
    } else if params.simd_width >= 128 && hw.simd.max_vector_width_bits >= 128 {
        flags.push("-mavx".into());
    }

    flags
}

/// Predict speedup using cost model
fn predict_speedup(spec: &KernelSpec, params: &TransformParams, kind: TransformKind) -> f64 {
    let cost_model = CostModel::new();
    let _ = kind;

    let features = if spec.is_generic {
        let unit = generic_all_unit_stride(spec);
        CostFeatures {
            loop_depth: spec.depth,
            trip_count: 1000, // default; the generic path has no concrete trip count here
            element_size: 8,
            working_set_bytes: 1024 * 1024,
            working_set_category: WorkingSetCategory::L2,
            memory_accesses: spec.generic_accesses.len().max(1),
            compute_intensity: 1.0,
            stride_pattern: if unit { StridePattern::Unit } else { StridePattern::Variable },
            stride_value: None,
            access_pattern: if unit { AccessPattern::UnitStride } else { AccessPattern::Strided },
            arithmetic_intensity_category: ArithmeticIntensityCategory::Axpy,
            dependency_type: DependencyType::None,
            is_parallelizable: params.thread_count > 1,
            tile_size: params.tile_sizes.first().copied().unwrap_or(0),
            simd_width: params.simd_width,
            thread_count: params.thread_count,
            numa_locality: 0.9,
            reuse_distance: if params.tile_sizes.first().copied().unwrap_or(0) > 0 { 1.0 } else { 100.0 },
        }
    } else {
        CostFeatures {
        loop_depth: spec.depth,
        trip_count: 1000, // default
        element_size: 8,
        working_set_bytes: 1024 * 1024,
        working_set_category: WorkingSetCategory::L2,
        memory_accesses: spec.inputs.len() + spec.outputs.len(),
        compute_intensity: match spec.name.as_str() {
            "gemm" => 4.0,
            "transpose" => 0.5,
            _ => 1.0,
        },
        stride_pattern: StridePattern::Unit,
        stride_value: None,
        access_pattern: AccessPattern::UnitStride,
        arithmetic_intensity_category: match spec.name.as_str() {
            "gemm" => ArithmeticIntensityCategory::MatMul,
            "transpose" => ArithmeticIntensityCategory::Copy,
            _ => ArithmeticIntensityCategory::Axpy,
        },
        dependency_type: DependencyType::None,
        is_parallelizable: params.thread_count > 1,
        tile_size: params.tile_sizes.first().copied().unwrap_or(0),
        simd_width: params.simd_width,
        thread_count: params.thread_count,
        numa_locality: 0.9,
        reuse_distance: if params.tile_sizes.first().copied().unwrap_or(0) > 0 { 1.0 } else { 100.0 },
        }
    };

    cost_model.predict(&features)
}

/// Hardware model for flags
fn hw_for_flags(spec: &KernelSpec) -> &HardwareModel {
    // Return a reference to a static HardwareModel
    static HW: std::sync::OnceLock<HardwareModel> = std::sync::OnceLock::new();
    HW.get_or_init(HardwareModel::detect)
}

/// Tile sizes offered for the tiling transforms of the hardcoded kernels.
/// 32 is the L1-sized default; 64 is the second point the bench sanity checks
/// exercise (transpose tiling 32 AND 64), so the catalog must be able to
/// produce it — a requested tile size with no matching candidate used to fall
/// back to the untransformed baseline and measured ~1.0x.
const HARDCODED_TILES: [usize; 2] = [32, 64];

/// Is transform `kind` sound to OFFER for a loop Layer 1 classified as
/// `loop_kind`?
///
/// The candidate catalog is an offer: every tuple it returns is compiled and
/// run AS EMITTED (by the autotuner, the bench harness, and the runtime), so
/// a kind whose emitted transformation reorders or parallelizes iterations is
/// sound to offer only when the classification proves the reordering legal.
/// An unoffered candidate costs a measurement; a wrongly-offered one is a
/// wrong answer with a speedup number attached — so every uncertain case
/// refuses.
///
/// Per kind, by what the EMITTED transformation actually does:
///
/// * [`TransformKind::Baseline`] applies no transformation — always sound.
/// * [`TransformKind::Tiling`] blocks the iteration space. The tiled nest
///   visits the IV domain in exactly the untiled order (tiles partition the
///   domain, elements ascend within a tile), so it is a locality-only
///   transformation — sound for every classification, carried dependence or
///   not.
/// * [`TransformKind::Simd`] / [`TransformKind::TiledSimd`] execute
///   `simd_width / element_size` consecutive innermost iterations
///   concurrently. That is illegal when a dependence is carried on the
///   innermost IV, and `LoopKind` does not record WHICH level carries a
///   dependence — only [`LoopKind::Doall`] (no dependences at all) proves
///   the vectorization legal.
/// * [`TransformKind::Parallel`] / [`TransformKind::TiledParallel`] run
///   outermost-loop iterations (or tiles of them) concurrently under
///   `#pragma omp parallel for`; [`TransformKind::SimdParallel`] /
///   [`TransformKind::Full`] do that AND vectorize. Same requirement: no
///   carried dependence, which only `Doall` establishes.
/// * [`LoopKind::Dopar`] (runtime-checkable edges) and
///   [`LoopKind::Forall`] (backward carried distances, RHS-first) name real
///   parallelization STRATEGIES — a runtime guard, a RHS-first ordering —
///   that the emitted candidate does not carry. Offering the plain
///   parallel/SIMD form for them is the same soundness-of-offer bug as
///   offering it for [`LoopKind::Sequential`], so they refuse too.
/// * [`LoopKind::Sequential`] has a certified carried dependence and
///   [`LoopKind::Unknown`] is undecided: both get the sound kinds only.
fn kind_sound_for(kind: TransformKind, loop_kind: &LoopKind) -> bool {
    match kind {
        // No transformation, and order-preserving blocking: sound always.
        TransformKind::Baseline | TransformKind::Tiling => true,
        // Reordering / parallelizing forms: only a proved dependence-free
        // classification licenses them.
        TransformKind::Simd
        | TransformKind::TiledSimd
        | TransformKind::Parallel
        | TransformKind::TiledParallel
        | TransformKind::SimdParallel
        | TransformKind::Full => matches!(loop_kind, LoopKind::Doall),
    }
}

/// Drop every transform whose kind is not sound to offer for `loop_kind`
/// (see [`kind_sound_for`]). `Baseline` always survives, so the catalog is
/// never empty.
fn retain_sound_kinds(
    transforms: &mut Vec<(TransformKind, Option<usize>, Option<usize>)>,
    loop_kind: &LoopKind,
) {
    transforms.retain(|(kind, _, _)| kind_sound_for(*kind, loop_kind));
}

/// Get applicable transformations for a kernel - returns
/// `(kind, simd_width, tile_size)` triples. `None` in the SIMD slot means "the
/// kind's default width"; `None` in the tile slot means "the kind's default
/// tile".
///
/// The returned list is filtered by the loop's classification
/// ([`LoopIR::loop_kind`]): parallel/SIMD kinds are offered only for a
/// `Doall` loop, every other classification gets the sound kinds
/// (`Baseline`, `Tiling`) — see [`kind_sound_for`].
fn get_applicable_transforms(
    loop_ir: &LoopIR,
    hw: &HardwareModel,
) -> Vec<(TransformKind, Option<usize>, Option<usize>)> {
    let mut transforms = vec![(TransformKind::Baseline, None, None)];
    let max_simd = hw.simd.max_vector_width_bits;
    let simd_widths: Vec<usize> = [128, 256, 512].into_iter()
        .filter(|&w| w <= max_simd)
        .collect();

    // Generic (m0-derived) path: baseline + tiling + parallel + tiled-parallel
    // + SIMD (unit-stride only) + SIMD-parallel/Full (unit-stride, threaded).
    // One tile size keeps the catalog bounded.
    if let Some(info) = &loop_ir.generic {
        transforms.push((TransformKind::Tiling, None, None));
        if hw.cpu.total_logical_cores > 1 {
            transforms.push((TransformKind::Parallel, None, None));
            transforms.push((TransformKind::TiledParallel, None, None));
        }
        // Unit stride in the innermost IV means the index advances by one
        // ELEMENT per innermost step: coefficient 1 AND IV step 1. A
        // stepped innermost IV is a strided access — no contiguous vector
        // load exists for it, so the SIMD kinds are not offered (a gather
        // is never guessed).
        let innermost_step = loop_ir.ivs.last().map(|iv| iv.step).unwrap_or(1);
        let unit = !info.accesses.is_empty()
            && innermost_step == 1
            && info.accesses.iter().all(|a| a.innermost_coeff == 1);
        if unit {
            for w in &simd_widths {
                transforms.push((TransformKind::Simd, Some(*w), None));
                transforms.push((TransformKind::TiledSimd, Some(*w), None));
                if hw.cpu.total_logical_cores > 1 {
                    transforms.push((TransformKind::SimdParallel, Some(*w), None));
                    transforms.push((TransformKind::Full, Some(*w), None));
                }
            }
        }
        retain_sound_kinds(&mut transforms, &loop_ir.loop_kind);
        return transforms;
    }

    match loop_ir.name.as_str() {
        "copy" => {
            // Parallel + SIMD variants first (widest SIMD first): for a
            // memory-bound copy these are the transforms that pay off, so a
            // truncated candidate set still captures the real speedup.
            if hw.cpu.total_logical_cores > 1 {
                for w in simd_widths.iter().rev() {
                    transforms.push((TransformKind::SimdParallel, Some(*w), None));
                }
                transforms.push((TransformKind::Parallel, None, None));
            }
            // SIMD-only variants for each supported width.
            for w in &simd_widths {
                transforms.push((TransformKind::Simd, Some(*w), None));
            }
        }
        "strided_copy" => {
            if hw.cpu.total_logical_cores > 1 {
                transforms.push((TransformKind::Parallel, None, None));
            }
            // A strided read cannot use contiguous vector loads, but a manual
            // gather (`set_pd` of `simd_factor` scalars) plus a contiguous
            // vector store is a real vectorization, so the SIMD variants are
            // emitted and the measurement decides. Emitting nothing here left
            // the harness's strided-SIMD sanity check permanently unexercised.
            for w in &simd_widths {
                transforms.push((TransformKind::Simd, Some(*w), None));
                transforms.push((TransformKind::TiledSimd, Some(*w), None));
            }
        }
        "transpose" => {
            for tile in HARDCODED_TILES {
                transforms.push((TransformKind::Tiling, None, Some(tile)));
            }
            if hw.cpu.total_logical_cores > 1 {
                transforms.push((TransformKind::Parallel, None, None));
                for tile in HARDCODED_TILES {
                    transforms.push((TransformKind::TiledParallel, None, Some(tile)));
                }
            }
            // Transpose doesn't benefit from SIMD directly
        }
        "gemm" => {
            for tile in HARDCODED_TILES {
                transforms.push((TransformKind::Tiling, None, Some(tile)));
            }
            for w in &simd_widths {
                transforms.push((TransformKind::Simd, Some(*w), None));
                transforms.push((TransformKind::TiledSimd, Some(*w), None));
            }
            if hw.cpu.total_logical_cores > 1 {
                transforms.push((TransformKind::Parallel, None, None));
                for tile in HARDCODED_TILES {
                    transforms.push((TransformKind::TiledParallel, None, Some(tile)));
                }
                for w in &simd_widths {
                    transforms.push((TransformKind::SimdParallel, Some(*w), None));
                    transforms.push((TransformKind::Full, Some(*w), None));
                }
            }
        }
        _ => {}
    }

    retain_sound_kinds(&mut transforms, &loop_ir.loop_kind);
    transforms
}

/// Parameters for transform kind. `simd_width_opt` overrides the kind's default
/// SIMD width; `tile_opt` overrides its default tile size.
fn params_for_kind(
    kind: TransformKind,
    loop_ir: &LoopIR,
    hw: &HardwareModel,
    simd_width_opt: Option<usize>,
    tile_opt: Option<usize>,
) -> TransformParams {
    let max_simd = hw.simd.max_vector_width_bits;
    let max_threads = hw.cpu.total_logical_cores;
    let simd_width = simd_width_opt.unwrap_or(max_simd.min(256));
    let tile = tile_opt.unwrap_or(32);
    let tile_sizes = || vec![tile];

    match kind {
        // The baseline applies no transformation: no tiling, no SIMD, one
        // thread. (Reporting a phantom tile size here would make the cost
        // model charge tile overhead and predict a slowdown.)
        TransformKind::Baseline => TransformParams {
            tile_sizes: vec![],
            simd_width: 0,
            thread_count: 1,
            tile_level: 0,
            use_openmp: false,
            use_intrinsics: false,
            prefetch_distance: None,
            omp_schedule: None,
        },
        TransformKind::Tiling => TransformParams {
            tile_sizes: tile_sizes(),
            simd_width: 0,
            thread_count: 1,
            tile_level: 0,
            use_openmp: false,
            use_intrinsics: false,
            prefetch_distance: None,
            omp_schedule: None,
        },
        TransformKind::Simd => TransformParams {
            tile_sizes: vec![],
            simd_width,
            thread_count: 1,
            tile_level: 0,
            use_openmp: false,
            use_intrinsics: true,
            prefetch_distance: None,
            omp_schedule: None,
        },
        TransformKind::TiledSimd => TransformParams {
            tile_sizes: tile_sizes(),
            simd_width,
            thread_count: 1,
            tile_level: 0,
            use_openmp: false,
            use_intrinsics: true,
            prefetch_distance: None,
            omp_schedule: None,
        },
        TransformKind::Parallel => TransformParams {
            tile_sizes: vec![],
            simd_width: 0,
            thread_count: max_threads.min(4),
            tile_level: 0,
            use_openmp: true,
            use_intrinsics: false,
            prefetch_distance: None,
            omp_schedule: None,
        },
        TransformKind::TiledParallel => TransformParams {
            tile_sizes: tile_sizes(),
            simd_width: 0,
            thread_count: max_threads.min(4),
            tile_level: 0,
            use_openmp: true,
            use_intrinsics: false,
            prefetch_distance: None,
            omp_schedule: None,
        },
        TransformKind::SimdParallel => TransformParams {
            tile_sizes: vec![],
            simd_width,
            thread_count: max_threads.min(4),
            tile_level: 0,
            use_openmp: true,
            use_intrinsics: true,
            prefetch_distance: None,
            omp_schedule: None,
        },
        TransformKind::Full => TransformParams {
            tile_sizes: tile_sizes(),
            simd_width,
            thread_count: max_threads.min(4),
            tile_level: 0,
            use_openmp: true,
            use_intrinsics: true,
            prefetch_distance: None,
            omp_schedule: None,
        },
    }
}

/// The default candidate catalog for `loop_ir` on `hw`, as
/// `(kind, tile_size, simd_width, thread_count)` tuples.
///
/// This is the single source of truth for "which `(tile, simd, threads)`
/// configurations can the emitter actually produce": it runs the exact same
/// `get_applicable_transforms` + `params_for_kind` pipeline that
/// [`emit_candidates`] (and therefore the bench harness's `compile_kernel`)
/// uses to build candidates, so a measurement grid derived from this list
/// can never drift from what the emitter emits. The bench's full-corpus grid
/// (`spp/bench/src/generate.rs`) is enumerated from here.
///
/// Note this is the DEFAULT catalog (no [`AccelerationAdvice`]): advice can
/// add prefetch twins and extra tile points for the autotuner, but the bench
/// measures the default catalog.
///
/// The catalog is filtered by the loop's classification
/// ([`LoopIR::loop_kind`], attached at lowering time): parallel/SIMD kinds
/// appear only for a `Doall` loop, every other classification gets the sound
/// kinds (`Baseline`, `Tiling`) — see [`kind_sound_for`]. The bench's four
/// kernels are lowered from a Doall analysis, so their grid is unchanged.
pub fn catalog_candidates(
    loop_ir: &LoopIR,
    hw: &HardwareModel,
) -> Vec<(TransformKind, usize, usize, usize)> {
    get_applicable_transforms(loop_ir, hw)
        .into_iter()
        .map(|(kind, simd_width_opt, tile_opt)| {
            let params = params_for_kind(kind, loop_ir, hw, simd_width_opt, tile_opt);
            (
                kind,
                // Same reduction `emit_kernel` applies to build
                // `CompiledKernel::tile_size` — an empty tile list is the
                // untiled configuration, reported as 0.
                params.tile_sizes.first().copied().unwrap_or(0),
                params.simd_width,
                params.thread_count,
            )
        })
        .collect()
}

/// Create LoopIR from DependenceAnalysis for emission.
///
/// Only the four measured kernel names (`copy`, `strided_copy`,
/// `transpose`, `gemm`) have analysis-side shapes; any other name is
/// returned as `Err` — this function no longer panics. Use
/// [`loop_ir_from_m0`] to lower general loops.
pub fn loop_ir_from_analysis(analysis: &DependenceAnalysis, kernel_name: &str) -> Result<LoopIR, String> {
    // Create a basic LoopIR based on the kernel name
    let (depth, ivs, body, arrays) = match kernel_name {
        "copy" => Ok((
            1,
            vec![IVInfo { name: "i".into(), lower: 0, upper: 1000, step: 1 }],
            "b[i] = a[i];".into(),
            vec![
                ArraySpec { name: "a".into(), dimensions: vec!["n".into()], element_type: "double".into(), is_restrict: true },
                ArraySpec { name: "b".into(), dimensions: vec!["n".into()], element_type: "double".into(), is_restrict: true },
            ],
        )),
        "strided_copy" => Ok((
            1,
            vec![IVInfo { name: "i".into(), lower: 0, upper: 1000, step: 1 }],
            "b[i] = a[i * stride];".into(),
            vec![
                ArraySpec { name: "a".into(), dimensions: vec!["n * stride".into()], element_type: "double".into(), is_restrict: true },
                ArraySpec { name: "b".into(), dimensions: vec!["n".into()], element_type: "double".into(), is_restrict: true },
            ],
        )),
        "transpose" => Ok((
            2,
            vec![
                IVInfo { name: "i".into(), lower: 0, upper: 64, step: 1 },
                IVInfo { name: "j".into(), lower: 0, upper: 64, step: 1 },
            ],
            "b[j * rows + i] = a[i * cols + j];".into(),
            vec![
                ArraySpec { name: "a".into(), dimensions: vec!["rows * cols".into()], element_type: "double".into(), is_restrict: true },
                ArraySpec { name: "b".into(), dimensions: vec!["rows * cols".into()], element_type: "double".into(), is_restrict: true },
            ],
        )),
        "gemm" => Ok((
            3,
            vec![
                IVInfo { name: "i".into(), lower: 0, upper: 32, step: 1 },
                IVInfo { name: "j".into(), lower: 0, upper: 32, step: 1 },
                IVInfo { name: "k".into(), lower: 0, upper: 32, step: 1 },
            ],
            "C[i*N+j] += A[i*K+k] * B[k*N+j];".into(),
            vec![
                ArraySpec { name: "A".into(), dimensions: vec!["M * K".into()], element_type: "double".into(), is_restrict: true },
                ArraySpec { name: "B".into(), dimensions: vec!["K * N".into()], element_type: "double".into(), is_restrict: true },
                ArraySpec { name: "C".into(), dimensions: vec!["M * N".into()], element_type: "double".into(), is_restrict: true },
            ],
        )),
        _ => Err(format!(
            "unknown kernel {:?} — the analysis path only lowers the four measured kernels; use loop_ir_from_m0 for general loops",
            kernel_name
        )),
    }?;

    Ok(LoopIR {
        name: kernel_name.into(),
        depth,
        ivs,
        body,
        arrays,
        generic: None,
        // The analysis path always has Layer 1's classification in hand —
        // carry it so the catalog filter keys on the real kind (the bench's
        // `bench_analysis` is Doall, so its grid is unaffected).
        loop_kind: analysis.loop_kind.clone(),
    })
}

/// Emit the untransformed baseline kernel (no tiling / SIMD / parallelism).
/// Public counterpart to [`emit_tiled`] / [`emit_simd`].
pub fn emit_baseline(loop_ir: &LoopIR) -> CompiledKernel {
    let params = TransformParams {
        tile_sizes: vec![],
        simd_width: 0,
        thread_count: 1,
        tile_level: 0,
        use_openmp: false,
        use_intrinsics: false,
        prefetch_distance: None,
        omp_schedule: None,
    };
    emit_kernel(loop_ir, &params, TransformKind::Baseline)
}

/// Map an m0 element size (bytes) to a C scalar type.
fn elem_type_for_size(elem_size: i64) -> &'static str {
    match elem_size {
        8 => "double",
        4 => "float",
        2 => "short",
        1 => "char",
        _ => "double",
    }
}

/// Build a C index expression `coeff0*iv0 + coeff1*iv1 + ... + offset`.
fn build_index_expr(index: &[i64], offset: i64, iv_names: &[String]) -> String {
    // (is_positive, magnitude_text) terms, combined into a signed sum.
    let mut terms: Vec<(bool, String)> = Vec::new();
    for (coeff, name) in index.iter().zip(iv_names.iter()) {
        if *coeff == 0 {
            continue;
        }
        let mag = if coeff.abs() == 1 {
            name.clone()
        } else {
            format!("{} * {}", coeff.abs(), name)
        };
        terms.push((*coeff > 0, mag));
    }
    if offset != 0 {
        terms.push((offset > 0, offset.abs().to_string()));
    }
    if terms.is_empty() {
        return "0".to_string();
    }
    let mut s = String::new();
    for (i, (pos, txt)) in terms.iter().enumerate() {
        if i == 0 {
            if !*pos {
                s.push('-');
            }
            s.push_str(txt);
        } else {
            s.push_str(if *pos { " + " } else { " - " });
            s.push_str(txt);
        }
    }
    s
}

/// Reconstruct the C statements of a generic body, one per statement.
///
/// Each statement is `lhs = rhs;` where the RHS combines the statement's reads
/// with its operator. With 2+ reads and the default `Add` operator the reads
/// are summed — the m0 `Access` list records the arrays touched but not the
/// combining operator, so `+` (an axpy-shaped body) is the documented default.
fn reconstruct_generic_stmts(stmts: &[GenericStmt]) -> Vec<String> {
    stmts
        .iter()
        .map(|s| {
            let lhs = format!("{}[{}]", s.write.base, s.write.index_expr);
            if s.reads.is_empty() {
                format!("{} = 0;", lhs)
            } else {
                let rhs: Vec<String> = s
                    .reads
                    .iter()
                    .map(|r| format!("{}[{}]", r.base, r.index_expr))
                    .collect();
                let joined = match s.op {
                    GenericBinOp::Add => rhs.join(" + "),
                    GenericBinOp::Mul => rhs.join(" * "),
                };
                format!("{} = {};", lhs, joined)
            }
        })
        .collect()
}

/// Reconstruct a single-statement C assignment body from a flat access list
/// (one write + N reads). Kept for callers that only have the flattened view;
/// multi-statement bodies go through [`reconstruct_generic_stmts`].
fn reconstruct_generic_body(accesses: &[GenericAccess]) -> String {
    match group_generic_stmts(accesses) {
        Ok(stmts) => reconstruct_generic_stmts(&stmts).join("\n"),
        Err(_) => String::new(),
    }
}

/// Emit a generic loop body (one line per statement) at the given indent.
fn emit_generic_body(code: &mut String, spec: &KernelSpec, indent: &str) {
    if spec.body_stmts.is_empty() {
        code.push_str(&format!("{}{}\n", indent, spec.body_template));
        return;
    }
    for stmt in &spec.body_stmts {
        code.push_str(&format!("{}{}\n", indent, stmt));
    }
}

/// Build a generic [`LoopIR`] from an `m0::ir::Loop` for the affine subset:
/// constant IV bounds, affine single-subscript accesses (`base[coeff*iv + offset]`),
/// and an assignment body of 1..=[`MAX_GENERIC_STMTS`] statements (one write plus
/// N reads each). The four named kernels remain fast paths via
/// [`loop_ir_from_analysis`]; any shape outside the affine subset returns `Err`
/// (never panics).
/// Lower a general `m0::ir::Loop` into the generic emitter's `LoopIR`,
/// attaching [`LoopKind::Unknown`] as the classification.
///
/// An `m0::ir::Loop` carries no dependence classification (that is Layer 1's
/// `DependenceAnalysis`), and the catalog filter refuses parallel/SIMD offers
/// when the classification is unknown — so a caller that has run Layer 1
/// should use [`loop_ir_from_m0_with_kind`] with the real kind instead. This
/// wrapper exists so the classification-free call sites keep compiling and
/// stay sound-by-refusal.
pub fn loop_ir_from_m0(loop_: &m0::ir::Loop) -> Result<LoopIR, String> {
    loop_ir_from_m0_with_kind(loop_, LoopKind::Unknown)
}

/// Lower a general `m0::ir::Loop` into the generic emitter's `LoopIR`,
/// attaching `loop_kind` (Layer 1's classification of this loop) so the
/// candidate catalog is filtered by it — see [`LoopIR::loop_kind`] and
/// [`kind_sound_for`].
pub fn loop_ir_from_m0_with_kind(
    loop_: &m0::ir::Loop,
    loop_kind: LoopKind,
) -> Result<LoopIR, String> {
    // Reject non-standard loop forms.
    if loop_.recursion.is_some() {
        return Err("loop carries recursion metadata (not an affine loop nest)".into());
    }
    if loop_.chase.is_some() {
        return Err("loop carries pointer-chase metadata (not an affine loop nest)".into());
    }
    let depth = loop_.depth;
    if depth == 0 || depth > 4 {
        return Err(format!("depth {} out of range [1,4]", depth));
    }
    if loop_.ivs.len() != depth {
        return Err(format!("depth {} but {} IVs", depth, loop_.ivs.len()));
    }

    // The generic emitters emit 0-based nests with a literal per-IV step
    // (`for (iv = 0; iv < n_iv; iv += step)`). A non-zero lower bound is
    // outside that emitted form, and a non-positive step is not a loop at
    // all (m0's own `Loop::validate` rejects both), so they are refused
    // here rather than silently lowered to a different loop than the one
    // m0 described. Stepped IVs ARE lowered — the emitters bake the step
    // into the loop increment and the tile strides.
    for iv in &loop_.ivs {
        if iv.lower != 0 {
            return Err(format!(
                "IV '{}' has non-zero lower bound {}; the generic emitters emit 0-based nests (lower must be 0)",
                iv.name, iv.lower
            ));
        }
        if iv.step <= 0 {
            return Err(format!(
                "IV '{}' has non-positive step {}; a loop step must be > 0",
                iv.name, iv.step
            ));
        }
    }

    let iv_names: Vec<String> = loop_.ivs.iter().map(|iv| iv.name.clone()).collect();

    // Validate the affine subset and collect accesses.
    let mut accesses: Vec<GenericAccess> = Vec::with_capacity(loop_.body.len());
    let mut writes = 0usize;
    let mut elem_size: Option<i64> = None;
    for a in &loop_.body {
        if !matches!(a.index_kind, m0::ir::IndexKind::Affine) {
            return Err(format!(
                "access on base '{}' uses a non-affine index kind",
                a.base
            ));
        }
        if a.indirect.is_some() || a.range.is_some() || a.guard.is_some() || a.expr.is_some() {
            return Err(format!(
                "access on base '{}' uses indirection/range/guard/surface-expr (outside affine subset)",
                a.base
            ));
        }
        let offset = match a.offset.as_const() {
            Some(o) => o,
            None => {
                return Err(format!(
                    "access on base '{}' has a non-constant offset",
                    a.base
                ))
            }
        };
        if a.index.len() != depth {
            return Err(format!(
                "access on base '{}' has index arity {} != depth {}",
                a.base,
                a.index.len(),
                depth
            ));
        }
        if a.elem_size <= 0 {
            return Err(format!("access on base '{}' has non-positive elem_size", a.base));
        }
        elem_size = Some(elem_size.map_or(a.elem_size, |e| e.min(a.elem_size)));

        let is_write = matches!(a.kind, m0::ir::AccessKind::Write);
        if is_write {
            writes += 1;
        }
        let index_expr = build_index_expr(&a.index, offset, &iv_names);
        // Unit stride: exactly base[innermost_iv], offset 0, coeff 1 on the
        // innermost IV and 0 on all others.
        let is_unit_stride = offset == 0
            && a.index.iter().enumerate().all(|(k, &c)| {
                if k + 1 == depth {
                    c == 1
                } else {
                    c == 0
                }
            });
        accesses.push(GenericAccess {
            base: a.base.clone(),
            is_write,
            index_expr,
            innermost_coeff: a.index[depth - 1],
            is_unit_stride,
        });
    }

    if writes == 0 {
        return Err("generic body has no write access (not an assignment body)".to_string());
    }
    if writes > MAX_GENERIC_STMTS {
        return Err(format!(
            "generic body has {} write accesses (assignment statements); the generic emitter supports up to {}",
            writes, MAX_GENERIC_STMTS
        ));
    }

    let elem_size = elem_size.unwrap_or(8);
    let elem_type = elem_type_for_size(elem_size).to_string();

    // Bound parameter names, one per IV.
    let bound_params: Vec<String> = iv_names.iter().map(|n| format!("n_{}", n)).collect();

    let body = reconstruct_generic_body(&accesses);

    // Distinct base arrays for the LoopIR.arrays list.
    let mut arrays: Vec<ArraySpec> = Vec::new();
    for a in &accesses {
        if !arrays.iter().any(|s| s.name == a.base) {
            arrays.push(ArraySpec {
                name: a.base.clone(),
                dimensions: vec![],
                element_type: elem_type.clone(),
                is_restrict: true,
            });
        }
    }

    let ivs: Vec<IVInfo> = loop_
        .ivs
        .iter()
        .map(|iv| IVInfo {
            name: iv.name.clone(),
            lower: iv.lower,
            upper: iv.upper,
            step: iv.step,
        })
        .collect();

    let info = GenericLoopInfo::from_accesses(accesses, bound_params, elem_type)
        .map_err(|e| format!("cannot lower loop body: {}", e))?;

    Ok(LoopIR {
        name: "m0_generic".into(),
        depth,
        ivs,
        body,
        arrays,
        generic: Some(info),
        loop_kind,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_emit_baseline_copy() {
        let loop_ir = LoopIR {
            name: "copy".into(),
            depth: 1,
            ivs: vec![IVInfo { name: "i".into(), lower: 0, upper: 100, step: 1 }],
            body: "b[i] = a[i];".into(),
            arrays: vec![
                ArraySpec { name: "a".into(), dimensions: vec!["n".into()], element_type: "double".into(), is_restrict: true },
                ArraySpec { name: "b".into(), dimensions: vec!["n".into()], element_type: "double".into(), is_restrict: true },
            ],
            generic: None,
            loop_kind: LoopKind::Doall,
        };

        let code = emit_tiled(&loop_ir, 32);
        assert!(code.source.contains("b[i] = a[i]"));
        assert!(code.source.contains("ii"));
        assert_eq!(code.tile_size, 32);
    }

    #[test]
    fn test_emit_simd_copy() {
        let loop_ir = LoopIR {
            name: "copy".into(),
            depth: 1,
            ivs: vec![IVInfo { name: "i".into(), lower: 0, upper: 100, step: 1 }],
            body: "b[i] = a[i];".into(),
            arrays: vec![
                ArraySpec { name: "a".into(), dimensions: vec!["n".into()], element_type: "double".into(), is_restrict: true },
                ArraySpec { name: "b".into(), dimensions: vec!["n".into()], element_type: "double".into(), is_restrict: true },
            ],
            generic: None,
            loop_kind: LoopKind::Doall,
        };

        let code = emit_simd(&loop_ir, 256);
        assert!(code.source.contains("_mm256_loadu_pd"));
        assert!(code.source.contains("_mm256_storeu_pd"));
        assert_eq!(code.simd_width, 256);
    }

    #[test]
    fn test_emit_full_gemm_simd128_uses_valid_intrinsics() {
        // Regression: the GEMM `Full` branch once emitted `_mm128_setzero_pd`
        // (and friends) for a 128-bit request. There is no `_mm128_` prefix —
        // 128-bit doubles use the bare `_mm_` one — so every GEMM
        // tile+SIMD128+threads candidate failed to compile and the medium
        // corpus lost three rows to `measurement_failed: Compile failed`.
        let loop_ir = LoopIR {
            name: "gemm".into(),
            depth: 3,
            ivs: vec![
                IVInfo { name: "i".into(), lower: 0, upper: 32, step: 1 },
                IVInfo { name: "j".into(), lower: 0, upper: 32, step: 1 },
                IVInfo { name: "k".into(), lower: 0, upper: 32, step: 1 },
            ],
            body: "C[i*N+j] += A[i*K+k] * B[k*N+j];".into(),
            arrays: vec![],
            generic: None,
            loop_kind: LoopKind::Doall,
        };
        let params = TransformParams {
            tile_sizes: vec![32],
            simd_width: 128,
            thread_count: 4,
            tile_level: 0,
            use_openmp: true,
            use_intrinsics: true,
            prefetch_distance: None,
            omp_schedule: None,
        };
        let code = emit_kernel(&loop_ir, &params, TransformKind::Full);
        assert!(code.source.contains("_mm_setzero_pd"), "128-bit must use the bare _mm_ prefix");
        assert!(code.source.contains("_mm_loadu_pd"));
        assert!(code.source.contains("_mm_storeu_pd"));
        assert!(!code.source.contains("_mm128_"), "the _mm128_ prefix does not exist");
        assert!(code.source.contains("__m128d"));

        // The wider widths keep their prefixed intrinsics.
        for (width, prefix) in [(256, "_mm256_"), (512, "_mm512_")] {
            let params = TransformParams { simd_width: width, ..params.clone() };
            let code = emit_kernel(&loop_ir, &params, TransformKind::Full);
            assert!(code.source.contains(&format!("{}setzero_pd", prefix)));
            assert!(!code.source.contains("_mm128_"));
        }
    }

    #[test]
    fn test_emit_simd_strided_copy_is_a_real_gather() {
        // A strided read cannot use contiguous vector loads, so the SIMD
        // variant gathers `simd_factor` scalars with `set_pd` and stores one
        // contiguous vector. Emitting it (rather than nothing) is what lets
        // the harness's strided-SIMD sanity check measure reality.
        let loop_ir = LoopIR {
            name: "strided_copy".into(),
            depth: 1,
            ivs: vec![IVInfo { name: "i".into(), lower: 0, upper: 100, step: 1 }],
            body: "b[i] = a[i * stride];".into(),
            arrays: vec![
                ArraySpec { name: "a".into(), dimensions: vec!["n * stride".into()], element_type: "double".into(), is_restrict: true },
                ArraySpec { name: "b".into(), dimensions: vec!["n".into()], element_type: "double".into(), is_restrict: true },
            ],
            generic: None,
            loop_kind: LoopKind::Doall,
        };
        let code = emit_simd(&loop_ir, 256);
        assert_eq!(code.simd_width, 256);
        assert!(code.source.contains("_mm256_set_pd"), "strided SIMD must gather, not pretend");
        assert!(code.source.contains("_mm256_storeu_pd"));
        assert!(code.source.contains("a[(i + 3) * stride]"), "4 lanes gathered high-to-low");
        assert!(code.source.contains("a[i * stride]"), "scalar tail remains");
        // The candidate catalog now offers the SIMD variants for this kernel.
        let hw = HardwareModel::detect_cached().clone();
        let candidates = emit_candidates(&loop_ir, &hw);
        assert!(candidates.iter().any(|c| c.kind == TransformKind::Simd));
        assert!(candidates.iter().any(|c| c.kind == TransformKind::TiledSimd));
    }

    #[test]
    fn test_emit_candidates() {
        let hw = HardwareModel::detect_cached().clone();
        let loop_ir = LoopIR {
            name: "gemm".into(),
            depth: 3,
            ivs: vec![
                IVInfo { name: "i".into(), lower: 0, upper: 32, step: 1 },
                IVInfo { name: "j".into(), lower: 0, upper: 32, step: 1 },
                IVInfo { name: "k".into(), lower: 0, upper: 32, step: 1 },
            ],
            body: "C[i*N+j] += A[i*K+k] * B[k*N+j];".into(),
            arrays: vec![],
            generic: None,
            loop_kind: LoopKind::Doall,
        };

        let candidates = emit_candidates(&loop_ir, &hw);
        assert!(!candidates.is_empty());
        assert!(candidates.iter().any(|c| c.kind == TransformKind::Baseline));
    }

    #[test]
    fn test_catalog_candidates_matches_emit_candidates() {
        // `catalog_candidates` is the single source of truth the bench grid
        // is derived from, so it must agree with the candidates
        // `emit_candidates` actually builds: same length, same order, same
        // kind, and the same (tile, simd, threads) per entry. If this pins
        // green, a grid enumerated from `catalog_candidates` contains only
        // configurations `compile_kernel` can match exactly.
        let hw = HardwareModel::detect_cached().clone();
        for kernel in ["copy", "strided_copy", "transpose", "gemm"] {
            let loop_ir = loop_ir_from_analysis(&bench_analysis(kernel), kernel).unwrap();
            let catalog = catalog_candidates(&loop_ir, &hw);
            let emitted = emit_candidates(&loop_ir, &hw);
            assert_eq!(
                catalog.len(),
                emitted.len(),
                "{}: catalog/emitted candidate count mismatch",
                kernel
            );
            assert!(!catalog.is_empty(), "{}: empty catalog", kernel);
            for ((kind, tile, simd, threads), c) in catalog.iter().zip(&emitted) {
                assert_eq!(*kind, c.kind, "{}: kind mismatch", kernel);
                assert_eq!(*tile, c.code.tile_size, "{}: tile mismatch", kernel);
                assert_eq!(*simd, c.code.simd_width, "{}: simd mismatch", kernel);
                assert_eq!(*threads, c.code.thread_count, "{}: threads mismatch", kernel);
            }
            // The Baseline candidate is (tile 0, simd 0, threads 1) — the
            // exact-match configuration compile_kernel must keep finding
            // for the candidate==baseline control row.
            assert!(
                catalog
                    .iter()
                    .any(|(k, t, s, th)| *k == TransformKind::Baseline
                        && *t == 0 && *s == 0 && *th == 1),
                "{}: the Baseline candidate (0, 0, 1) must be in the catalog",
                kernel
            );
        }
    }

    #[test]
    fn test_loop_ir_from_analysis_unknown_kernel_is_err() {
        // The analysis path only lowers the four measured kernels; an
        // unknown name must be a graceful Err (never a panic), because the
        // public autotuner feeds it caller-chosen kernel names.
        let analysis = bench_analysis("copy");
        let result = loop_ir_from_analysis(&analysis, "not_a_kernel");
        let err = result.expect_err("unknown kernel must be Err, not Ok");
        assert!(
            err.contains("not_a_kernel"),
            "error should name the unknown kernel: {}",
            err
        );
    }

    // ---- Generic (m0-derived) emitter path ----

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

    #[test]
    fn test_loop_ir_from_m0_copy() {
        // for (i = 0; i < 1000; i++) b[i] = a[i];
        let loop_ = m0_loop(
            1,
            vec![m0::ir::IV::new("i", 0, 1000, 1)],
            vec![
                m0_access(m0::ir::AccessKind::Write, "b", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "a", vec![1], 0),
            ],
        );
        let loop_ir = loop_ir_from_m0(&loop_).expect("copy-like loop should lower");
        assert_eq!(loop_ir.depth, 1);
        assert!(loop_ir.generic.is_some());

        let baseline = emit_baseline(&loop_ir);
        assert!(baseline.source.contains("for (long i = 0; i < n_i; i++)"));
        assert!(baseline.source.contains("b[i] = a[i];"));
        // Signature: a is a const input, b is the writable output, n_i is the bound.
        assert!(baseline.source.contains("const double *restrict a"));
        assert!(baseline.source.contains("double *restrict b"));
        assert!(baseline.source.contains("long n_i"));

        let tiled = emit_tiled(&loop_ir, 32);
        assert!(tiled.source.contains("ii"));
        assert!(tiled.source.contains("b[i] = a[i];"));
        assert_eq!(tiled.tile_size, 32);
    }

    #[test]
    fn test_loop_ir_from_m0_axpy() {
        // for (i = 0; i < 512; i++) c[i] = a[i] + b[i];
        let loop_ = m0_loop(
            1,
            vec![m0::ir::IV::new("i", 0, 512, 1)],
            vec![
                m0_access(m0::ir::AccessKind::Write, "c", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "a", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "b", vec![1], 0),
            ],
        );
        let loop_ir = loop_ir_from_m0(&loop_).expect("axpy-like loop should lower");
        let baseline = emit_baseline(&loop_ir);
        assert!(baseline.source.contains("c[i] = a[i] + b[i];"));
        assert!(baseline.source.contains("const double *restrict a"));
        assert!(baseline.source.contains("const double *restrict b"));
        assert!(baseline.source.contains("double *restrict c"));
    }

    #[test]
    fn test_loop_ir_from_m0_strided() {
        // for (i = 0; i < 1000; i++) b[i] = a[2 * i];
        let loop_ = m0_loop(
            1,
            vec![m0::ir::IV::new("i", 0, 1000, 1)],
            vec![
                m0_access(m0::ir::AccessKind::Write, "b", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "a", vec![2], 0),
            ],
        );
        let loop_ir = loop_ir_from_m0_with_kind(&loop_, LoopKind::Doall)
            .expect("strided loop should lower");
        let baseline = emit_baseline(&loop_ir);
        assert!(baseline.source.contains("b[i] = a[2 * i];"));

        // Strided (non-unit) access must NOT get a SIMD candidate.
        let hw = HardwareModel::detect_cached().clone();
        let candidates = emit_candidates(&loop_ir, &hw);
        assert!(candidates.iter().any(|c| c.kind == TransformKind::Baseline));
        assert!(candidates.iter().any(|c| c.kind == TransformKind::Tiling));
        assert!(!candidates.iter().any(|c| c.kind == TransformKind::Simd));
    }

    #[test]
    fn test_loop_ir_from_m0_stepped_iv_emits_stepped_nest() {
        // for (i = 0; i < 100; i += 2) b[i] = a[i]; — the generic emitters
        // must bake the IV step into the loop increment. They used to emit a
        // unit-step nest, silently computing a DIFFERENT loop (found by the
        // spp/tests/candidate_fuzz.rs differential harness; 100 loops in
        // m0's real corpus carry a stepped IV).
        let loop_ = m0_loop(
            1,
            vec![m0::ir::IV::new("i", 0, 100, 2)],
            vec![
                m0_access(m0::ir::AccessKind::Write, "b", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "a", vec![1], 0),
            ],
        );
        let loop_ir = loop_ir_from_m0_with_kind(&loop_, LoopKind::Doall)
            .expect("stepped loop should lower");
        let baseline = emit_baseline(&loop_ir);
        assert!(
            baseline.source.contains("for (long i = 0; i < n_i; i += 2)"),
            "stepped IV must keep its step: {}",
            baseline.source
        );

        // A stepped innermost IV is a strided access (stride 2 elements):
        // no contiguous vector load exists, so no SIMD candidate.
        let hw = HardwareModel::detect_cached().clone();
        let candidates = emit_candidates(&loop_ir, &hw);
        assert!(candidates.iter().any(|c| c.kind == TransformKind::Baseline));
        assert!(candidates.iter().any(|c| c.kind == TransformKind::Tiling));
        assert!(!candidates.iter().any(|c| c.kind == TransformKind::Simd));

        // Tiled: the tile loop strides tile_size * step (64) and the element
        // loop steps by step (2), so the tiles still partition the IV's
        // domain exactly.
        let tiled = emit_tiled(&loop_ir, 32);
        assert!(
            tiled.source.contains("for (long ii = 0; ii < n_i; ii += 64)"),
            "tile stride must be tile_size * step: {}",
            tiled.source
        );
        assert!(
            tiled.source.contains("for (long i = ii; i < i_tend; i += 2)"),
            "element loop must step by the IV step: {}",
            tiled.source
        );

        // 2-D: a stepped OUTER IV keeps the innermost unit stride, so SIMD
        // is still offered and only the outer loop carries the step.
        let loop2 = m0_loop(
            2,
            vec![m0::ir::IV::new("i", 0, 64, 2), m0::ir::IV::new("j", 0, 64, 1)],
            vec![
                m0_access(m0::ir::AccessKind::Write, "b", vec![64, 1], 0),
                m0_access(m0::ir::AccessKind::Read, "a", vec![64, 1], 0),
            ],
        );
        let ir2 = loop_ir_from_m0_with_kind(&loop2, LoopKind::Doall)
            .expect("2-D stepped-outer loop should lower");
        let base2 = emit_baseline(&ir2);
        assert!(base2.source.contains("for (long i = 0; i < n_i; i += 2)"), "{}", base2.source);
        assert!(base2.source.contains("for (long j = 0; j < n_j; j++)"), "{}", base2.source);
        let cands2 = emit_candidates(&ir2, &hw);
        let simd2 = cands2
            .iter()
            .find(|c| c.kind == TransformKind::Simd)
            .expect("unit-stride innermost keeps its SIMD candidate");
        assert!(
            simd2.code.source.contains("for (long i = 0; i < n_i; i += 2)"),
            "the SIMD form's outer loop must carry the step: {}",
            simd2.code.source
        );
    }

    #[test]
    fn test_loop_ir_from_m0_rejects_nonzero_lower_and_bad_step() {
        // The generic emitters emit 0-based nests with a literal step, so a
        // non-zero lower bound or a non-positive step must be refused here
        // rather than silently lowered to a different loop (m0's own
        // `Loop::validate` rejects the latter too).
        let loop_ = m0_loop(
            1,
            vec![m0::ir::IV::new("i", 3, 100, 1)],
            vec![
                m0_access(m0::ir::AccessKind::Write, "b", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "a", vec![1], 0),
            ],
        );
        let err = loop_ir_from_m0(&loop_).expect_err("non-zero lower bound must be rejected");
        assert!(err.contains("non-zero lower bound"), "error should name the bound: {}", err);

        let loop_ = m0_loop(
            1,
            vec![m0::ir::IV::new("i", 0, 100, 0)],
            vec![
                m0_access(m0::ir::AccessKind::Write, "b", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "a", vec![1], 0),
            ],
        );
        let err = loop_ir_from_m0(&loop_).expect_err("zero step must be rejected");
        assert!(err.contains("non-positive step"), "error should name the step: {}", err);
    }

    #[test]
    fn test_loop_ir_from_m0_2d_transpose_like() {
        // for i, for j: b[i + 64*j] = a[64*i + j]  (rows == cols == 64)
        let loop_ = m0_loop(
            2,
            vec![
                m0::ir::IV::new("i", 0, 64, 1),
                m0::ir::IV::new("j", 0, 64, 1),
            ],
            vec![
                m0_access(m0::ir::AccessKind::Write, "b", vec![1, 64], 0),
                m0_access(m0::ir::AccessKind::Read, "a", vec![64, 1], 0),
            ],
        );
        let loop_ir = loop_ir_from_m0_with_kind(&loop_, LoopKind::Doall)
            .expect("2-D loop should lower");
        let baseline = emit_baseline(&loop_ir);
        assert!(baseline.source.contains("for (long i = 0; i < n_i; i++)"));
        assert!(baseline.source.contains("for (long j = 0; j < n_j; j++)"));
        assert!(baseline.source.contains("b[i + 64 * j] = a[64 * i + j];"));

        let tiled = emit_tiled(&loop_ir, 16);
        assert!(tiled.source.contains("ii"));
        assert!(tiled.source.contains("jj"));
        assert!(tiled.source.contains("b[i + 64 * j] = a[64 * i + j];"));

        // The transpose's write is strided in the innermost IV (b[i + 64*j]
        // advances by 64 per j), so the innermost loop is NOT vectorizable and
        // no SIMD-bearing candidate is offered.
        let hw = HardwareModel::detect_cached().clone();
        let candidates = emit_candidates(&loop_ir, &hw);
        assert!(!candidates.iter().any(|c| c.kind == TransformKind::Simd));
        assert!(!candidates.iter().any(|c| c.kind == TransformKind::TiledSimd));
    }

    #[test]
    fn test_loop_ir_from_m0_unit_stride_offers_simd() {
        let loop_ = m0_loop(
            1,
            vec![m0::ir::IV::new("i", 0, 1000, 1)],
            vec![
                m0_access(m0::ir::AccessKind::Write, "b", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "a", vec![1], 0),
            ],
        );
        let loop_ir = loop_ir_from_m0_with_kind(&loop_, LoopKind::Doall).unwrap();
        let hw = HardwareModel::detect_cached().clone();
        let candidates = emit_candidates(&loop_ir, &hw);
        // Unit-stride copy should offer a SIMD candidate.
        assert!(candidates.iter().any(|c| c.kind == TransformKind::Simd));
        let simd = candidates.iter().find(|c| c.kind == TransformKind::Simd).unwrap();
        assert!(simd.code.source.contains("_mm256_") || simd.code.source.contains("_mm512_") || simd.code.source.contains("_mm_"));
    }

    #[test]
    fn test_loop_ir_from_m0_rejects_non_affine() {
        // Non-affine index kind → Err (no panic).
        let mut a = m0_access(m0::ir::AccessKind::Read, "a", vec![1], 0);
        a.index_kind = m0::ir::IndexKind::Product(m0::ir::IndexExpr::IV(0));
        let loop_ = m0_loop(1, vec![m0::ir::IV::new("i", 0, 100, 1)], vec![a]);
        assert!(loop_ir_from_m0(&loop_).is_err());
    }

    #[test]
    fn test_loop_ir_from_m0_rejects_two_writes() {
        // Two writes, neither with any read: each statement's stored value is
        // not determined by the access list, so the body cannot be lowered
        // soundly (emitting a guessed `= 0` would be wrong for e.g.
        // `b[i] = 5.0`). Multi-statement bodies ARE emitted when every
        // statement's value is derivable from its reads (see
        // test_loop_ir_from_m0_multi_statement_body); this no-read shape is
        // rejected instead.
        let loop_ = m0_loop(
            1,
            vec![m0::ir::IV::new("i", 0, 100, 1)],
            vec![
                m0_access(m0::ir::AccessKind::Write, "b", vec![1], 0),
                m0_access(m0::ir::AccessKind::Write, "c", vec![1], 0),
            ],
        );
        assert!(loop_ir_from_m0(&loop_).is_err());
    }

    #[test]
    fn test_loop_ir_from_m0_rejects_recursion() {
        let mut loop_ = m0_loop(
            1,
            vec![m0::ir::IV::new("i", 0, 100, 1)],
            vec![m0_access(m0::ir::AccessKind::Write, "b", vec![1], 0)],
        );
        loop_.recursion = Some(m0::ir::Recursion {
            func: "f".into(),
            iv_name: "i".into(),
            iv_init: 0,
            iv_step: 1,
            iv_bound: 100,
            bound_op: m0::ir::CmpOp::Lt,
            other_params: vec![],
            companion: None,
        });
        assert!(loop_ir_from_m0(&loop_).is_err());
    }

    #[test]
    fn test_loop_ir_from_m0_rejects_nonconst_offset() {
        let mut a = m0_access(m0::ir::AccessKind::Read, "a", vec![1], 0);
        a.offset = m0::ir::OffsetValue::Param(m0::param_expr::ParamExpr::Param("p".into()));
        let loop_ = m0_loop(
            1,
            vec![m0::ir::IV::new("i", 0, 100, 1)],
            vec![m0_access(m0::ir::AccessKind::Write, "b", vec![1], 0), a],
        );
        assert!(loop_ir_from_m0(&loop_).is_err());
    }

    #[test]
    fn test_generic_emitted_c_compiles() {
        let cc = match std::process::Command::new("cc").arg("--version").output() {
            Ok(o) if o.status.success() => "cc",
            _ => {
                eprintln!("no C compiler; skipping generic compile check");
                return;
            }
        };
        let loop_ = m0_loop(
            1,
            vec![m0::ir::IV::new("i", 0, 1000, 1)],
            vec![
                m0_access(m0::ir::AccessKind::Write, "b", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "a", vec![1], 0),
            ],
        );
        let loop_ir = loop_ir_from_m0(&loop_).unwrap();
        let baseline = emit_baseline(&loop_ir);
        let tiled = emit_tiled(&loop_ir, 32);
        let simd = emit_simd(&loop_ir, 256);

        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("bench/generated/autotune");
        std::fs::create_dir_all(&dir).unwrap();

        let cases: [(&str, &str, Vec<&str>); 3] = [
            ("generic_baseline", &baseline.source, vec![]),
            ("generic_tiled", &tiled.source, vec![]),
            ("generic_simd", &simd.source, vec!["-mavx2"]),
        ];
        for (name, src, extra) in cases {
            let path = dir.join(format!("{}.c", name));
            std::fs::write(&path, src).unwrap();
            let mut cmd = std::process::Command::new(cc);
            cmd.arg("-c").arg("-std=c11").arg("-O2");
            for e in &extra {
                cmd.arg(e);
            }
            cmd.arg(&path);
            let out = cmd.output().expect("compile invocation");
            assert!(
                out.status.success(),
                "generic {} failed to compile: {}",
                name,
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    // ---- Roadmap item 4: multi-statement bodies + 2-D tiled nests ----

    #[test]
    fn test_loop_ir_from_m0_multi_statement_body() {
        // for (i = 0; i < 512; i++) { a[i] = b[i] + c[i]; d[i] = a[i] + e[i]; }
        // The m0 Access list is in program order, so each write opens a
        // statement and the reads up to the next write are its RHS.
        let loop_ = m0_loop(
            1,
            vec![m0::ir::IV::new("i", 0, 512, 1)],
            vec![
                m0_access(m0::ir::AccessKind::Write, "a", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "b", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "c", vec![1], 0),
                m0_access(m0::ir::AccessKind::Write, "d", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "a", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "e", vec![1], 0),
            ],
        );
        let loop_ir = loop_ir_from_m0(&loop_).expect("two-statement body should lower");
        let info = loop_ir.generic.as_ref().expect("generic payload");
        assert_eq!(info.stmts.len(), 2, "two assignment statements");
        assert_eq!(info.stmts[0].write.base, "a");
        assert_eq!(info.stmts[0].reads.len(), 2);
        assert_eq!(info.stmts[0].reads[0].base, "b");
        assert_eq!(info.stmts[0].reads[1].base, "c");
        assert_eq!(info.stmts[1].write.base, "d");
        assert_eq!(info.stmts[1].reads.len(), 2);
        // Statement 2 reads the array statement 1 wrote — legal in program order.
        assert_eq!(info.stmts[1].reads[0].base, "a");
        assert_eq!(info.stmts[1].reads[1].base, "e");
        // The flattened view is write-then-reads per statement, in body order.
        let bases: Vec<&str> = info.accesses.iter().map(|a| a.base.as_str()).collect();
        assert_eq!(bases, vec!["a", "b", "c", "d", "a", "e"]);

        let baseline = emit_baseline(&loop_ir);
        assert!(baseline.source.contains("a[i] = b[i] + c[i];"), "stmt 1: {}", baseline.source);
        assert!(baseline.source.contains("d[i] = a[i] + e[i];"), "stmt 2: {}", baseline.source);
        // `a` is written (stmt 1) and read (stmt 2): it is a writable output,
        // never a const input.
        assert!(baseline.source.contains("double *restrict a"));
        assert!(baseline.source.contains("double *restrict d"));
        assert!(baseline.source.contains("const double *restrict b"));
        assert!(baseline.source.contains("const double *restrict c"));
        assert!(baseline.source.contains("const double *restrict e"));
        assert!(!baseline.source.contains("const double *restrict a"));
    }

    #[test]
    fn test_loop_ir_from_m0_three_statements() {
        // for (i...) { x[i] = y[i] + z[i]; w[i] = x[i] + y[i]; v[i] = w[i] + z[i]; }
        let loop_ = m0_loop(
            1,
            vec![m0::ir::IV::new("i", 0, 256, 1)],
            vec![
                m0_access(m0::ir::AccessKind::Write, "x", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "y", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "z", vec![1], 0),
                m0_access(m0::ir::AccessKind::Write, "w", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "x", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "y", vec![1], 0),
                m0_access(m0::ir::AccessKind::Write, "v", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "w", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "z", vec![1], 0),
            ],
        );
        let loop_ir = loop_ir_from_m0(&loop_).expect("three-statement body should lower");
        assert_eq!(loop_ir.generic.as_ref().unwrap().stmts.len(), 3);
        let baseline = emit_baseline(&loop_ir);
        for expect in [
            "x[i] = y[i] + z[i];",
            "w[i] = x[i] + y[i];",
            "v[i] = w[i] + z[i];",
        ] {
            assert!(baseline.source.contains(expect), "missing {} in {}", expect, baseline.source);
        }
    }

    #[test]
    fn test_loop_ir_from_m0_rejects_too_many_statements() {
        // Five writes exceeds MAX_GENERIC_STMTS → Err, never a panic.
        let mut body = Vec::new();
        for k in 0..5 {
            body.push(m0_access(m0::ir::AccessKind::Write, &format!("w{}", k), vec![1], 0));
            body.push(m0_access(m0::ir::AccessKind::Read, "a", vec![1], 0));
        }
        let loop_ = m0_loop(1, vec![m0::ir::IV::new("i", 0, 64, 1)], body);
        let err = loop_ir_from_m0(&loop_).expect_err("five statements must be rejected");
        assert!(err.contains("statement"), "error should name the limit: {}", err);
    }

    #[test]
    fn test_generic_multi_statement_transforms() {
        // for (i = 0; i < 1024; i++) { a[i] = b[i] + c[i]; d[i] = a[i] + e[i]; }
        let loop_ = m0_loop(
            1,
            vec![m0::ir::IV::new("i", 0, 1024, 1)],
            vec![
                m0_access(m0::ir::AccessKind::Write, "a", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "b", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "c", vec![1], 0),
                m0_access(m0::ir::AccessKind::Write, "d", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "a", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "e", vec![1], 0),
            ],
        );
        let loop_ir = loop_ir_from_m0(&loop_).unwrap();

        // Tiled: the tile loop wraps BOTH statements, in program order.
        let tiled = emit_tiled(&loop_ir, 32);
        assert!(tiled.source.contains("for (long ii = 0; ii < n_i; ii += 32)"));
        assert!(tiled.source.contains("if (i_tend > n_i) i_tend = n_i;"));
        assert!(tiled.source.contains("for (long i = ii; i < i_tend; i++)"));
        assert!(tiled.source.contains("a[i] = b[i] + c[i];"));
        assert!(tiled.source.contains("d[i] = a[i] + e[i];"));

        // Parallel: the OpenMP pragma plus both statements inside the loop.
        let params = TransformParams {
            tile_sizes: vec![],
            simd_width: 0,
            thread_count: 4,
            tile_level: 0,
            use_openmp: true,
            use_intrinsics: false,
            prefetch_distance: None,
            omp_schedule: None,
        };
        let parallel = emit_kernel(&loop_ir, &params, TransformKind::Parallel);
        assert!(parallel.source.contains("#pragma omp parallel for num_threads(4)"));
        assert!(parallel.source.contains("for (long i = 0; i < n_i; i++)"));
        assert!(parallel.source.contains("a[i] = b[i] + c[i];"));
        assert!(parallel.source.contains("d[i] = a[i] + e[i];"));
        assert_eq!(parallel.thread_count, 4);

        // SIMD: every statement is vectorized, in program order, and the
        // scalar tail repeats both statements.
        let simd = emit_simd(&loop_ir, 256);
        assert!(simd.source.contains("_mm256_loadu_pd(&b[i])"));
        assert!(simd.source.contains("_mm256_loadu_pd(&c[i])"));
        assert!(simd.source.contains("_mm256_storeu_pd(&a[i]"));
        assert!(simd.source.contains("_mm256_loadu_pd(&a[i])"));
        assert!(simd.source.contains("_mm256_loadu_pd(&e[i])"));
        assert!(simd.source.contains("_mm256_storeu_pd(&d[i]"));
        // The vector loop body must contain the store of statement 1 BEFORE
        // the load of statement 2 (statement 2 reads what statement 1 wrote).
        let store_a = simd.source.find("_mm256_storeu_pd(&a[i]").unwrap();
        let load_a = simd.source.find("_mm256_loadu_pd(&a[i])").unwrap();
        assert!(store_a < load_a, "stmt 1's store must precede stmt 2's load");
    }

    #[test]
    fn test_generic_2d_stencil_tiled_and_parallel() {
        // 2-D stencil-like nest with affine 2-D indices:
        //   for (i = 0; i < 64; i++)
        //     for (j = 0; j < 64; j++)
        //       out[64*i + j] = in[64*i + j] + in[64*i + j - 64];
        let loop_ = m0_loop(
            2,
            vec![
                m0::ir::IV::new("i", 0, 64, 1),
                m0::ir::IV::new("j", 0, 64, 1),
            ],
            vec![
                m0_access(m0::ir::AccessKind::Write, "out", vec![64, 1], 0),
                m0_access(m0::ir::AccessKind::Read, "in", vec![64, 1], 0),
                m0_access(m0::ir::AccessKind::Read, "in", vec![64, 1], -64),
            ],
        );
        let loop_ir = loop_ir_from_m0(&loop_).expect("2-D stencil should lower");
        assert_eq!(loop_ir.depth, 2);

        let baseline = emit_baseline(&loop_ir);
        assert!(baseline.source.contains("for (long i = 0; i < n_i; i++)"));
        assert!(baseline.source.contains("for (long j = 0; j < n_j; j++)"));
        assert!(baseline.source.contains("out[64 * i + j] = in[64 * i + j] + in[64 * i + j - 64];"));

        // Tiled: the standard ii/jj tile loops with boundary clamps on both
        // levels, wrapping the (single) body statement.
        let tiled = emit_tiled(&loop_ir, 16);
        assert!(tiled.source.contains("for (long ii = 0; ii < n_i; ii += 16)"));
        assert!(tiled.source.contains("long i_tend = ii + 16;"));
        assert!(tiled.source.contains("if (i_tend > n_i) i_tend = n_i;"));
        assert!(tiled.source.contains("for (long i = ii; i < i_tend; i++)"));
        assert!(tiled.source.contains("for (long jj = 0; jj < n_j; jj += 16)"));
        assert!(tiled.source.contains("long j_tend = jj + 16;"));
        assert!(tiled.source.contains("if (j_tend > n_j) j_tend = n_j;"));
        assert!(tiled.source.contains("for (long j = jj; j < j_tend; j++)"));
        assert!(tiled.source.contains("out[64 * i + j] = in[64 * i + j] + in[64 * i + j - 64];"));
        assert_eq!(tiled.tile_size, 16);

        // Parallel: the pragma is on the OUTERMOST loop of the 2-D nest.
        let params = TransformParams {
            tile_sizes: vec![],
            simd_width: 0,
            thread_count: 4,
            tile_level: 0,
            use_openmp: true,
            use_intrinsics: false,
            prefetch_distance: None,
            omp_schedule: None,
        };
        let parallel = emit_kernel(&loop_ir, &params, TransformKind::Parallel);
        assert!(parallel.source.contains("#pragma omp parallel for num_threads(4)"));
        assert!(parallel.source.contains("for (long i = 0; i < n_i; i++)"));
        assert!(parallel.source.contains("for (long j = 0; j < n_j; j++)"));
        assert!(parallel.source.contains("out[64 * i + j] = in[64 * i + j] + in[64 * i + j - 64];"));

        // Tiled + parallel: pragma on the outer tile loop, both tile levels.
        let tp_params = TransformParams {
            tile_sizes: vec![32],
            simd_width: 0,
            thread_count: 4,
            tile_level: 0,
            use_openmp: true,
            use_intrinsics: false,
            prefetch_distance: None,
            omp_schedule: None,
        };
        let tiled_parallel = emit_kernel(&loop_ir, &tp_params, TransformKind::TiledParallel);
        assert!(tiled_parallel.source.contains("#pragma omp parallel for num_threads(4)"));
        assert!(tiled_parallel.source.contains("for (long ii = 0; ii < n_i; ii += 32)"));
        assert!(tiled_parallel.source.contains("for (long jj = 0; jj < n_j; jj += 32)"));
        assert!(tiled_parallel.source.contains("out[64 * i + j] = in[64 * i + j] + in[64 * i + j - 64];"));
    }

    #[test]
    fn test_generic_parallel_emits_prefetch_for_unit_stride() {
        // for (i = 0; i < 1000; i++) b[i] = a[i]; — both accesses advance by
        // exactly one element per innermost step, so the threaded generic
        // forms inject one guarded prefetch line per access when a distance
        // is advised.
        let loop_ = m0_loop(
            1,
            vec![m0::ir::IV::new("i", 0, 1000, 1)],
            vec![
                m0_access(m0::ir::AccessKind::Write, "b", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "a", vec![1], 0),
            ],
        );
        let loop_ir = loop_ir_from_m0(&loop_).expect("copy-like loop should lower");

        let params = TransformParams {
            tile_sizes: vec![],
            simd_width: 0,
            thread_count: 4,
            tile_level: 0,
            use_openmp: true,
            use_intrinsics: false,
            prefetch_distance: Some(8),
            omp_schedule: None,
        };
        let parallel = emit_kernel(&loop_ir, &params, TransformKind::Parallel);
        assert!(parallel.source.contains("__builtin_prefetch"));
        // Exact shape: address `i + 8`, guarded by the innermost loop's bound
        // as emitted (`n_i`); the write gets rw=1, the read rw=0.
        assert!(parallel
            .source
            .contains("if (i + 8 < n_i) __builtin_prefetch(&b[i + 8], 1, 3);"));
        assert!(parallel
            .source
            .contains("if (i + 8 < n_i) __builtin_prefetch(&a[i + 8], 0, 3);"));

        // The tiled-parallel form guards with the innermost IV loop's own
        // bound as emitted (`i_tend`, the clamped tile end).
        let tp_params = TransformParams { tile_sizes: vec![32], ..params.clone() };
        let tiled_parallel = emit_kernel(&loop_ir, &tp_params, TransformKind::TiledParallel);
        assert!(tiled_parallel
            .source
            .contains("if (i + 8 < i_tend) __builtin_prefetch(&a[i + 8], 0, 3);"));

        // Same params with the distance unset: no prefetch line at all.
        let params = TransformParams { prefetch_distance: None, ..params.clone() };
        let parallel = emit_kernel(&loop_ir, &params, TransformKind::Parallel);
        assert!(!parallel.source.contains("__builtin_prefetch"));
    }

    #[test]
    fn test_generic_prefetch_skips_non_unit_stride() {
        // for (i = 0; i < 1000; i++) b[2 * i] = a[2 * i]; — the read access
        // has innermost coefficient 2 (as does the write), so no guarded
        // prefetch line may be emitted: advancing a non-unit-stride C
        // expression by d is not string-safe — left to the hardware
        // prefetcher, never guessed.
        let loop_ = m0_loop(
            1,
            vec![m0::ir::IV::new("i", 0, 1000, 1)],
            vec![
                m0_access(m0::ir::AccessKind::Write, "b", vec![2], 0),
                m0_access(m0::ir::AccessKind::Read, "a", vec![2], 0),
            ],
        );
        let loop_ir = loop_ir_from_m0(&loop_).expect("strided loop should lower");
        let params = TransformParams {
            tile_sizes: vec![],
            simd_width: 0,
            thread_count: 4,
            tile_level: 0,
            use_openmp: true,
            use_intrinsics: false,
            prefetch_distance: Some(8),
            omp_schedule: None,
        };
        let parallel = emit_kernel(&loop_ir, &params, TransformKind::Parallel);
        assert!(parallel.source.contains("b[2 * i] = a[2 * i];"));
        assert!(
            !parallel.source.contains("__builtin_prefetch"),
            "non-unit-stride accesses must be left to the hardware prefetcher"
        );
    }

    #[test]
    fn test_generic_simd_parallel_emits_vector_loop() {
        // for (i = 0; i < 1000; i++) b[i] = a[i]; — unit innermost stride, so
        // the SimdParallel generic form is the blocked parallel-for with a
        // vector loop plus a scalar tail per block (the hardcoded copy's
        // shape).
        let loop_ = m0_loop(
            1,
            vec![m0::ir::IV::new("i", 0, 1000, 1)],
            vec![
                m0_access(m0::ir::AccessKind::Write, "b", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "a", vec![1], 0),
            ],
        );
        let loop_ir = loop_ir_from_m0(&loop_).expect("copy-like loop should lower");
        let params = TransformParams {
            tile_sizes: vec![],
            simd_width: 256,
            thread_count: 4,
            tile_level: 0,
            use_openmp: true,
            use_intrinsics: true,
            prefetch_distance: None,
            omp_schedule: None,
        };
        let sp = emit_kernel(&loop_ir, &params, TransformKind::SimdParallel);
        assert!(sp.source.contains("#pragma omp parallel for num_threads(4)"));
        assert!(sp.source.contains("_mm256_loadu_pd(&a[i])"));
        assert!(sp.source.contains("_mm256_storeu_pd(&b[i]"));
        assert!(sp.source.contains("#ifndef __AVX2__"));
        // The scalar tail survives.
        assert!(sp.source.contains("b[i] = a[i];"));
    }

    #[test]
    fn test_generic_simd_parallel_degrades_for_non_unit_stride() {
        // b[2 * i] = a[2 * i]; — a gather is never guessed: the SimdParallel
        // form degrades to the plain parallel body (pragma, no intrinsics).
        let loop_ = m0_loop(
            1,
            vec![m0::ir::IV::new("i", 0, 1000, 1)],
            vec![
                m0_access(m0::ir::AccessKind::Write, "b", vec![2], 0),
                m0_access(m0::ir::AccessKind::Read, "a", vec![2], 0),
            ],
        );
        let loop_ir = loop_ir_from_m0(&loop_).expect("strided loop should lower");
        let params = TransformParams {
            tile_sizes: vec![],
            simd_width: 256,
            thread_count: 4,
            tile_level: 0,
            use_openmp: true,
            use_intrinsics: true,
            prefetch_distance: None,
            omp_schedule: None,
        };
        let sp = emit_kernel(&loop_ir, &params, TransformKind::SimdParallel);
        assert!(sp.source.contains("#pragma omp parallel for num_threads(4)"));
        assert!(
            !sp.source.contains("_mm256_loadu_pd"),
            "non-unit-stride accesses must degrade to the plain parallel form"
        );
    }

    #[test]
    fn test_generic_full_emits_tiled_vector_parallel() {
        // 2-D unit-innermost-stride nest: the Full generic form parallelizes
        // the outermost tile loop, tiles both levels, and vectorizes the
        // innermost element loop.
        let loop_ = m0_loop(
            2,
            vec![
                m0::ir::IV::new("i", 0, 64, 1),
                m0::ir::IV::new("j", 0, 64, 1),
            ],
            vec![
                m0_access(m0::ir::AccessKind::Write, "out", vec![64, 1], 0),
                m0_access(m0::ir::AccessKind::Read, "in", vec![64, 1], 0),
            ],
        );
        let loop_ir = loop_ir_from_m0(&loop_).expect("2-D unit-stride loop should lower");
        let params = TransformParams {
            tile_sizes: vec![32],
            simd_width: 256,
            thread_count: 4,
            tile_level: 0,
            use_openmp: true,
            use_intrinsics: true,
            prefetch_distance: None,
            omp_schedule: None,
        };
        let full = emit_kernel(&loop_ir, &params, TransformKind::Full);
        assert!(full.source.contains("#pragma omp parallel for num_threads(4)"));
        // Outermost tile loop carries the pragma; the second level is tiled
        // by the nest helper.
        assert!(full.source.contains("for (long ii = 0; ii < n_i; ii += 32)"));
        assert!(full.source.contains("for (long jj = 0; jj < n_j; jj += 32)"));
        // Vectorized innermost.
        assert!(full.source.contains("_mm256_loadu_pd(&in[64 * i + j])"));
        assert!(full.source.contains("_mm256_storeu_pd(&out[64 * i + j]"));
    }

    #[test]
    fn test_generic_catalog_includes_simd_parallel() {
        // The generic catalog now offers SimdParallel and Full for
        // unit-innermost-stride loops on a multi-core host — and still offers
        // every tuple it had before (the bench grid derives from this
        // catalog; entries are only ever added).
        let loop_ = m0_loop(
            1,
            vec![m0::ir::IV::new("i", 0, 1000, 1)],
            vec![
                m0_access(m0::ir::AccessKind::Write, "b", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "a", vec![1], 0),
            ],
        );
        let loop_ir = loop_ir_from_m0_with_kind(&loop_, LoopKind::Doall)
            .expect("copy-like loop should lower");
        let hw = crate::layer3::HardwareModel::detect_cached();
        let catalog = catalog_candidates(&loop_ir, hw);
        let kinds = |k: TransformKind| catalog.iter().filter(|(c, ..)| *c == k).count();
        assert!(kinds(TransformKind::Baseline) >= 1);
        assert!(kinds(TransformKind::Tiling) >= 1);
        assert!(kinds(TransformKind::Parallel) >= 1);
        assert!(kinds(TransformKind::TiledParallel) >= 1);
        assert!(kinds(TransformKind::Simd) >= 1);
        assert!(kinds(TransformKind::TiledSimd) >= 1);
        if hw.cpu.total_logical_cores > 1 {
            assert!(
                kinds(TransformKind::SimdParallel) >= 1,
                "the generic catalog must offer SimdParallel for unit-stride loops"
            );
            assert!(
                kinds(TransformKind::Full) >= 1,
                "the generic catalog must offer Full for unit-stride loops"
            );
            assert!(catalog
                .iter()
                .any(|(k, ..)| matches!(k, TransformKind::SimdParallel | TransformKind::Full)));
        }
    }

    // ---- Classification filter (soundness of offer) ----

    /// The per-kind rule, pinned for every `LoopKind`: only `Doall` unlocks
    /// the reordering/parallelizing kinds; every other classification gets
    /// `Baseline` (always) and `Tiling` (order-preserving blocking).
    #[test]
    fn test_kind_sound_for_rule_table() {
        let sound = |k: TransformKind, lk: &LoopKind| kind_sound_for(k, lk);
        // Baseline and Tiling are sound for every classification.
        for lk in [
            LoopKind::Doall,
            LoopKind::Dopar,
            LoopKind::Forall,
            LoopKind::Sequential,
            LoopKind::Unknown,
        ] {
            assert!(sound(TransformKind::Baseline, &lk), "Baseline must be sound for {:?}", lk);
            assert!(sound(TransformKind::Tiling, &lk), "Tiling must be sound for {:?}", lk);
        }
        // The reordering/parallelizing kinds are Doall-only.
        for k in [
            TransformKind::Simd,
            TransformKind::TiledSimd,
            TransformKind::Parallel,
            TransformKind::TiledParallel,
            TransformKind::SimdParallel,
            TransformKind::Full,
        ] {
            assert!(sound(k, &LoopKind::Doall), "{:?} must be sound for Doall", k);
            for lk in [LoopKind::Dopar, LoopKind::Forall, LoopKind::Sequential, LoopKind::Unknown] {
                assert!(
                    !sound(k, &lk),
                    "{:?} must NOT be offered for {:?} (the emitted form carries no \
                     runtime guard / RHS-first ordering / dependence analysis)",
                    k,
                    lk
                );
            }
        }
    }

    /// A copy-like generic loop lowered under each non-Doall classification
    /// offers ONLY the sound kinds — the zlib inftrees prefix-sum bug
    /// (docs/rlv/zlib.md §8.2): a Sequential loop's catalog used to offer a
    /// Simd-512 candidate that computed 31 wrong values out of 78.
    #[test]
    fn test_catalog_filter_non_doall_offers_only_sound_kinds() {
        let loop_ = m0_loop(
            1,
            vec![m0::ir::IV::new("i", 0, 1000, 1)],
            vec![
                m0_access(m0::ir::AccessKind::Write, "b", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "a", vec![1], 0),
            ],
        );
        let hw = HardwareModel::detect_cached().clone();
        for lk in [LoopKind::Dopar, LoopKind::Forall, LoopKind::Sequential, LoopKind::Unknown] {
            let ir = loop_ir_from_m0_with_kind(&loop_, lk.clone())
                .expect("copy-like loop should lower");
            let catalog = catalog_candidates(&ir, &hw);
            assert!(
                catalog.iter().all(|(k, ..)| kind_sound_for(*k, &lk)),
                "{:?}: catalog offers an unsound kind: {:?}",
                lk,
                catalog
            );
            assert!(
                catalog.iter().any(|(k, ..)| *k == TransformKind::Baseline),
                "{:?}: the catalog must always keep Baseline",
                lk
            );
            assert!(
                catalog.iter().any(|(k, ..)| *k == TransformKind::Tiling),
                "{:?}: Tiling (order-preserving) must stay offered",
                lk
            );
            assert!(
                !catalog
                    .iter()
                    .any(|(k, ..)| matches!(k, TransformKind::Simd | TransformKind::TiledSimd
                        | TransformKind::Parallel | TransformKind::TiledParallel
                        | TransformKind::SimdParallel | TransformKind::Full)),
                "{:?}: no parallel/SIMD kind may be offered",
                lk
            );
        }
    }

    /// The Doall catalog is EXACTLY the pre-filter catalog: the filter must
    /// be a no-op for a proved dependence-free loop (the bench's four
    /// kernels are Doall, and its 40-candidate grid pin depends on this).
    /// The expected count is derived from the host, not hardcoded.
    #[test]
    fn test_catalog_filter_doall_catalog_unchanged() {
        let loop_ = m0_loop(
            1,
            vec![m0::ir::IV::new("i", 0, 1000, 1)],
            vec![
                m0_access(m0::ir::AccessKind::Write, "b", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "a", vec![1], 0),
            ],
        );
        let hw = HardwareModel::detect_cached().clone();
        let ir = loop_ir_from_m0_with_kind(&loop_, LoopKind::Doall).expect("should lower");
        let catalog = catalog_candidates(&ir, &hw);

        let widths: Vec<usize> = [128, 256, 512]
            .into_iter()
            .filter(|&w| w <= hw.simd.max_vector_width_bits)
            .collect();
        // Baseline + Tiling + (Parallel + TiledParallel if multicore) +
        // (Simd + TiledSimd) per width + (SimdParallel + Full) per width if
        // multicore.
        let mut expected = 2;
        if hw.cpu.total_logical_cores > 1 {
            expected += 2;
        }
        expected += 2 * widths.len();
        if hw.cpu.total_logical_cores > 1 {
            expected += 2 * widths.len();
        }
        assert_eq!(
            catalog.len(),
            expected,
            "the Doall generic catalog changed shape: {:?}",
            catalog.iter().map(|(k, t, s, th)| format!("{:?}({},{},{})", k, t, s, th)).collect::<Vec<_>>()
        );
    }

    /// The four hardcoded kernels: a Doall analysis keeps the full catalog
    /// (the bench grid), a Sequential analysis strips it to the sound kinds.
    #[test]
    fn test_catalog_filter_hardcoded_kernels_follow_classification() {
        let hw = HardwareModel::detect_cached().clone();
        let mut doall_total = 0usize;
        for kernel in ["copy", "strided_copy", "transpose", "gemm"] {
            let doall_ir = loop_ir_from_analysis(&bench_analysis(kernel), kernel).unwrap();
            let doall = catalog_candidates(&doall_ir, &hw);
            doall_total += doall.len();
            assert!(
                doall.iter().any(|(k, ..)| *k == TransformKind::Baseline),
                "{}: Doall catalog lost Baseline",
                kernel
            );

            let mut seq_analysis = bench_analysis(kernel);
            seq_analysis.loop_kind = LoopKind::Sequential;
            let seq_ir = loop_ir_from_analysis(&seq_analysis, kernel).unwrap();
            let seq = catalog_candidates(&seq_ir, &hw);
            assert!(
                seq.iter().all(|(k, ..)| kind_sound_for(*k, &LoopKind::Sequential)),
                "{}: Sequential catalog offers an unsound kind: {:?}",
                kernel,
                seq
            );
            assert!(
                !seq.iter().any(|(k, ..)| matches!(k, TransformKind::Simd
                    | TransformKind::TiledSimd
                    | TransformKind::Parallel
                    | TransformKind::TiledParallel
                    | TransformKind::SimdParallel
                    | TransformKind::Full)),
                "{}: Sequential catalog must not offer parallel/SIMD kinds",
                kernel
            );
            // The sound kinds survive: Baseline always, Tiling for the
            // tiled kernels (transpose, gemm).
            assert!(seq.iter().any(|(k, ..)| *k == TransformKind::Baseline));
            if matches!(kernel, "transpose" | "gemm") {
                assert!(
                    seq.iter().any(|(k, ..)| *k == TransformKind::Tiling),
                    "{}: Tiling must stay offered for a Sequential loop",
                    kernel
                );
            }
        }
        // On this 8-core AVX-512 host the Doall grid is the bench's 40
        // candidates (copy 8 + strided_copy 8 + transpose 6 + gemm 18).
        if hw.cpu.total_logical_cores > 1 && hw.simd.max_vector_width_bits >= 512 {
            assert_eq!(
                doall_total, 40,
                "the bench's 40-candidate grid pin moved: {} total over the four kernels",
                doall_total
            );
        }
    }

    #[test]
    fn test_generic_deep_nest_does_not_panic() {
        // A hand-built LoopIR deeper than the tile-variable table must
        // degrade to generated names, not panic (loop_ir_from_m0 rejects
        // depth > 4, but the emitter is also reachable with a raw LoopIR).
        let ivs: Vec<IVInfo> = (0..5)
            .map(|k| IVInfo { name: format!("i{}", k), lower: 0, upper: 8, step: 1 })
            .collect();
        let accesses = vec![
            GenericAccess {
                base: "b".into(),
                is_write: true,
                index_expr: "i4".into(),
                innermost_coeff: 1,
                is_unit_stride: true,
            },
            GenericAccess {
                base: "a".into(),
                is_write: false,
                index_expr: "i4".into(),
                innermost_coeff: 1,
                is_unit_stride: true,
            },
        ];
        let bound_params: Vec<String> = (0..5).map(|k| format!("n_i{}", k)).collect();
        let info = GenericLoopInfo::new(
            group_generic_stmts(&accesses).unwrap(),
            bound_params,
            "double".into(),
        );
        let loop_ir = LoopIR {
            name: "deep".into(),
            depth: 5,
            ivs,
            body: "b[i4] = a[i4];".into(),
            arrays: vec![],
            generic: Some(info),
            loop_kind: LoopKind::Doall,
        };
        let baseline = emit_baseline(&loop_ir);
        assert!(baseline.source.contains("for (long i4 = 0; i4 < n_i4; i4++)"));
        let tiled = emit_tiled(&loop_ir, 16);
        assert!(tiled.source.contains("for (long t4 = 0; t4 < n_i4; t4 += 16)"));
        assert!(tiled.source.contains("if (i4_tend > n_i4) i4_tend = n_i4;"));
    }

    #[test]
    fn test_generic_multi_statement_and_2d_compile() {
        // The new generic shapes must produce compilable C, not just
        // plausible text: multi-statement baseline/tiled/SIMD/parallel and
        // the 2-D stencil's tiled/parallel variants.
        let cc = match std::process::Command::new("cc").arg("--version").output() {
            Ok(o) if o.status.success() => "cc",
            _ => {
                eprintln!("no C compiler; skipping generic compile check");
                return;
            }
        };
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("bench/generated/autotune");
        std::fs::create_dir_all(&dir).unwrap();

        let multi = m0_loop(
            1,
            vec![m0::ir::IV::new("i", 0, 1024, 1)],
            vec![
                m0_access(m0::ir::AccessKind::Write, "a", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "b", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "c", vec![1], 0),
                m0_access(m0::ir::AccessKind::Write, "d", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "a", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "e", vec![1], 0),
            ],
        );
        let multi_ir = loop_ir_from_m0(&multi).unwrap();
        let stencil = m0_loop(
            2,
            vec![
                m0::ir::IV::new("i", 0, 64, 1),
                m0::ir::IV::new("j", 0, 64, 1),
            ],
            vec![
                m0_access(m0::ir::AccessKind::Write, "out", vec![64, 1], 0),
                m0_access(m0::ir::AccessKind::Read, "in", vec![64, 1], 0),
                m0_access(m0::ir::AccessKind::Read, "in", vec![64, 1], -64),
            ],
        );
        let stencil_ir = loop_ir_from_m0(&stencil).unwrap();

        let parallel_params = TransformParams {
            tile_sizes: vec![],
            simd_width: 0,
            thread_count: 4,
            tile_level: 0,
            use_openmp: true,
            use_intrinsics: false,
            prefetch_distance: None,
            omp_schedule: None,
        };
        let tiled_parallel_params = TransformParams {
            tile_sizes: vec![32],
            simd_width: 0,
            thread_count: 4,
            tile_level: 0,
            use_openmp: true,
            use_intrinsics: false,
            prefetch_distance: None,
            omp_schedule: None,
        };

        let cases: Vec<(String, String, Vec<String>)> = vec![
            ("multi_baseline".into(), emit_baseline(&multi_ir).source, vec![]),
            ("multi_tiled".into(), emit_tiled(&multi_ir, 32).source, vec![]),
            ("multi_simd".into(), emit_simd(&multi_ir, 256).source, vec!["-mavx2".into()]),
            (
                "multi_parallel".into(),
                emit_kernel(&multi_ir, &parallel_params, TransformKind::Parallel).source,
                vec!["-fopenmp".into()],
            ),
            ("stencil_tiled".into(), emit_tiled(&stencil_ir, 16).source, vec![]),
            (
                "stencil_parallel".into(),
                emit_kernel(&stencil_ir, &parallel_params, TransformKind::Parallel).source,
                vec!["-fopenmp".into()],
            ),
            (
                "stencil_tiled_parallel".into(),
                emit_kernel(&stencil_ir, &tiled_parallel_params, TransformKind::TiledParallel).source,
                vec!["-fopenmp".into()],
            ),
        ];

        for (name, src, extra) in cases {
            let path = dir.join(format!("{}.c", name));
            std::fs::write(&path, &src).unwrap();
            let mut cmd = std::process::Command::new(cc);
            cmd.arg("-c").arg("-std=c11").arg("-O2");
            for e in &extra {
                cmd.arg(e);
            }
            cmd.arg(&path);
            let out = cmd.output().expect("compile invocation");
            assert!(
                out.status.success(),
                "generic {} failed to compile: {}",
                name,
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    /// Compile `source` + `driver` with `cc`, run the binary, and return its
    /// stdout. Panics (with the compiler stderr) if the build fails. Shared by
    /// the generic execution-correctness tests below.
    fn run_generic_kernel(stem: &str, source: &str, driver: &str, extra: &[&str]) -> String {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("bench/generated/autotune");
        std::fs::create_dir_all(&dir).unwrap();
        let src_path = dir.join(format!("{}.c", stem));
        let bin_path = dir.join(stem);
        std::fs::write(&src_path, format!("{}\n{}", source, driver)).unwrap();
        let mut cmd = std::process::Command::new("cc");
        cmd.arg("-O2")
            .arg("-std=c11")
            .arg("-march=native")
            .arg("-o")
            .arg(&bin_path)
            .arg(&src_path)
            .arg("-lm");
        for e in extra {
            cmd.arg(e);
        }
        let out = cmd.output().expect("compile invocation");
        assert!(
            out.status.success(),
            "{} failed to compile: {}",
            stem,
            String::from_utf8_lossy(&out.stderr)
        );
        let run = std::process::Command::new(&bin_path).output().expect("run invocation");
        String::from_utf8_lossy(&run.stdout).to_string()
    }

    #[test]
    fn test_generic_multi_statement_simd_computes_correct_results() {
        // for (i = 0; i < 37; i++) { a[i] = b[i] + c[i]; d[i] = a[i] + e[i]; }
        // The SIMD path vectorizes BOTH statements in program order; statement
        // 2 reads the array statement 1 just wrote, so the store must precede
        // the load. Brute-force oracle: the same two statements, scalar. N is
        // not a multiple of the vector width, so the scalar tail runs too.
        match std::process::Command::new("cc").arg("--version").output() {
            Ok(o) if o.status.success() => {}
            _ => {
                eprintln!("no C compiler; skipping multi-statement SIMD correctness check");
                return;
            }
        }
        let loop_ = m0_loop(
            1,
            vec![m0::ir::IV::new("i", 0, 37, 1)],
            vec![
                m0_access(m0::ir::AccessKind::Write, "a", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "b", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "c", vec![1], 0),
                m0_access(m0::ir::AccessKind::Write, "d", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "a", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "e", vec![1], 0),
            ],
        );
        let loop_ir = loop_ir_from_m0(&loop_).unwrap();
        let simd = emit_simd(&loop_ir, 256);
        let driver = r#"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
int main(void) {
    const long N = 37;
    double *a = malloc(N * sizeof(double));
    double *b = malloc(N * sizeof(double));
    double *c = malloc(N * sizeof(double));
    double *d = malloc(N * sizeof(double));
    double *e = malloc(N * sizeof(double));
    double *ra = malloc(N * sizeof(double));
    double *rd = malloc(N * sizeof(double));
    for (long k = 0; k < N; k++) {
        b[k] = 0.25 + (double)(k % 5) * 0.5;
        c[k] = 0.125 + (double)(k % 3) * 0.25;
        e[k] = 0.5 + (double)(k % 7) * 0.125;
        a[k] = -1.0; d[k] = -1.0;
    }
    kernel_m0_generic(b, c, e, a, d, N);
    for (long k = 0; k < N; k++) { ra[k] = b[k] + c[k]; rd[k] = ra[k] + e[k]; }
    double maxerr = 0.0;
    for (long k = 0; k < N; k++) {
        double ea = fabs(a[k] - ra[k]); if (ea > maxerr) maxerr = ea;
        double ed = fabs(d[k] - rd[k]); if (ed > maxerr) maxerr = ed;
    }
    printf(maxerr < 1e-12 ? "OK %g\n" : "MISMATCH %g\n", maxerr);
    return maxerr < 1e-12 ? 0 : 1;
}
"#;
        let stdout = run_generic_kernel("generic_multi_simd_correct", &simd.source, driver, &["-mavx2"]);
        assert!(stdout.starts_with("OK"), "multi-statement SIMD wrong: {}", stdout.trim());
    }

    #[test]
    fn test_generic_2d_innermost_simd_computes_correct_results() {
        // 2-D axpy: for (i<R) for (j<C) out[C*i+j] = in1[C*i+j] + in2[C*i+j].
        // Every access is unit stride in the innermost IV (j), so the generic
        // path offers Simd and TiledSimd and must vectorize the innermost loop.
        // Brute-force oracle: the same expression, scalar. C is not a multiple
        // of the vector width, so the scalar tail is exercised.
        match std::process::Command::new("cc").arg("--version").output() {
            Ok(o) if o.status.success() => {}
            _ => {
                eprintln!("no C compiler; skipping 2-D innermost SIMD correctness check");
                return;
            }
        }
        let r = 5i64;
        let c = 13i64;
        let loop_ = m0_loop(
            2,
            vec![
                m0::ir::IV::new("i", 0, r, 1),
                m0::ir::IV::new("j", 0, c, 1),
            ],
            vec![
                m0_access(m0::ir::AccessKind::Write, "out", vec![c, 1], 0),
                m0_access(m0::ir::AccessKind::Read, "in1", vec![c, 1], 0),
                m0_access(m0::ir::AccessKind::Read, "in2", vec![c, 1], 0),
            ],
        );
        let loop_ir = loop_ir_from_m0_with_kind(&loop_, LoopKind::Doall)
            .expect("2-D axpy should lower");
        assert_eq!(loop_ir.depth, 2);

        // The catalog must offer both SIMD-bearing kinds for a unit-innermost
        // 2-D body.
        let hw = HardwareModel::detect_cached().clone();
        let candidates = emit_candidates(&loop_ir, &hw);
        assert!(
            candidates.iter().any(|c| c.kind == TransformKind::Simd),
            "2-D unit-innermost body should offer Simd"
        );
        assert!(
            candidates.iter().any(|c| c.kind == TransformKind::TiledSimd),
            "2-D unit-innermost body should offer TiledSimd"
        );

        let driver = r#"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
int main(void) {
    const long R = 5, C = 13;
    long n = R * C;
    double *in1 = malloc(n * sizeof(double));
    double *in2 = malloc(n * sizeof(double));
    double *out = malloc(n * sizeof(double));
    double *ref = malloc(n * sizeof(double));
    for (long k = 0; k < n; k++) {
        in1[k] = 0.25 + (double)(k % 5) * 0.5;
        in2[k] = 0.125 + (double)(k % 3) * 0.25;
        out[k] = -1.0;
    }
    kernel_m0_generic(in1, in2, out, R, C);
    for (long i = 0; i < R; i++)
        for (long j = 0; j < C; j++)
            ref[C * i + j] = in1[C * i + j] + in2[C * i + j];
    double maxerr = 0.0;
    for (long k = 0; k < n; k++) { double e = fabs(out[k] - ref[k]); if (e > maxerr) maxerr = e; }
    printf(maxerr < 1e-12 ? "OK %g\n" : "MISMATCH %g\n", maxerr);
    return maxerr < 1e-12 ? 0 : 1;
}
"#;

        // Simd (no tiling): the innermost j loop is vectorized.
        let simd = emit_simd(&loop_ir, 256);
        assert!(
            simd.source.contains("_mm256_loadu_pd(&in1[13 * i + j])"),
            "2-D SIMD should vectorize the innermost loop: {}",
            simd.source
        );
        let out = run_generic_kernel("generic_2d_simd_correct", &simd.source, driver, &["-mavx2"]);
        assert!(out.starts_with("OK"), "2-D innermost SIMD wrong: {}", out.trim());

        // TiledSimd: outer tile loops + innermost vectorized element loop.
        let params = TransformParams {
            tile_sizes: vec![4],
            simd_width: 256,
            thread_count: 1,
            tile_level: 0,
            use_openmp: false,
            use_intrinsics: true,
            prefetch_distance: None,
            omp_schedule: None,
        };
        let tiled_simd = emit_kernel(&loop_ir, &params, TransformKind::TiledSimd);
        assert!(
            tiled_simd.source.contains("for (long ii = 0; ii < n_i; ii += 4)"),
            "tiled SIMD should carry the outer tile loop: {}",
            tiled_simd.source
        );
        assert!(
            tiled_simd.source.contains("_mm256_loadu_pd(&in1[13 * i + j])"),
            "tiled SIMD should vectorize the innermost loop: {}",
            tiled_simd.source
        );
        let out2 = run_generic_kernel("generic_2d_tiled_simd_correct", &tiled_simd.source, driver, &["-mavx2"]);
        assert!(out2.starts_with("OK"), "2-D tiled SIMD wrong: {}", out2.trim());
    }

    #[test]
    fn test_all_four_kernels_all_kinds_compile() {
        // Every (kernel, transform kind) pair the emitter can produce must
        // compile. This is the regression test for the emitted GEMM baseline,
        // which referenced an undeclared `sum` and therefore did not build at
        // all — the harness only found out when a candidate was requested.
        let cc = match std::process::Command::new("cc").arg("--version").output() {
            Ok(o) if o.status.success() => "cc",
            _ => {
                eprintln!("no C compiler; skipping kernel compile check");
                return;
            }
        };
        let hw = HardwareModel::detect_cached().clone();
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("bench/generated/autotune");
        std::fs::create_dir_all(&dir).unwrap();

        let kernels = ["copy", "strided_copy", "transpose", "gemm"];
        let kinds = [
            TransformKind::Baseline,
            TransformKind::Tiling,
            TransformKind::Simd,
            TransformKind::TiledSimd,
            TransformKind::Parallel,
            TransformKind::TiledParallel,
            TransformKind::SimdParallel,
            TransformKind::Full,
        ];
        let mut checked = 0usize;
        for kernel in kernels {
            let analysis = DependenceAnalysis {
                loop_hash: format!("{}_test", kernel),
                edges: vec![],
                loop_kind: LoopKind::Doall,
                reductions: vec![],
                recurrences: vec![],
                alias_info: crate::layer1::types::AliasInfo {
                    may_alias: vec![],
                    must_alias: vec![],
                    no_alias: vec![],
                    disjoint_arrays: vec![],
                },
                effect_summary: crate::layer1::types::EffectSummary {
                    reads: vec![],
                    writes: vec![],
                    allocates: vec![],
                    throws: false,
                    blocks: false,
                    atomic: false,
                    io: false,
                    unknown: false,
                },
                cross_loop_deps: vec![],
                non_affine_deps: vec![],
            };
            let loop_ir = loop_ir_from_analysis(&analysis, kernel).unwrap();
            for kind in kinds {
                let simd_opt = match kind {
                    TransformKind::Simd
                    | TransformKind::TiledSimd
                    | TransformKind::SimdParallel
                    | TransformKind::Full => Some(256),
                    _ => None,
                };
                let params = params_for_kind(kind, &loop_ir, &hw, simd_opt, None);
                let code = emit_kernel(&loop_ir, &params, kind);
                let name = format!("k_{}_{:?}", kernel, kind);
                let path = dir.join(format!("{}.c", name));
                std::fs::write(&path, &code.source).unwrap();
                let mut cmd = std::process::Command::new(cc);
                cmd.arg("-c")
                    .arg("-std=c11")
                    .arg("-O2")
                    .arg("-march=native");
                if params.simd_width >= 256 {
                    cmd.arg("-mavx2");
                } else if params.simd_width >= 128 {
                    cmd.arg("-mavx");
                }
                if params.thread_count > 1 {
                    cmd.arg("-fopenmp");
                }
                cmd.arg(&path);
                let out = cmd.output().expect("compile invocation");
                assert!(
                    out.status.success(),
                    "{} ({:?}) failed to compile: {}",
                    kernel,
                    kind,
                    String::from_utf8_lossy(&out.stderr)
                );
                checked += 1;
            }
        }
        assert_eq!(checked, 32, "4 kernels x 8 transform kinds");
    }

    #[test]
    fn test_emitted_kernels_compute_correct_results() {
        // Differential test with a brute-force oracle: every emitted candidate
        // must produce the SAME numbers as the straightforward reference loop,
        // not merely compile. This is the test that catches the emitted GEMM
        // SIMD paths, which loaded `&B[k*N+j]` as a vector over k (that vector
        // spans j) and therefore computed a wrong matmul while looking fine.
        let cc = match std::process::Command::new("cc").arg("--version").output() {
            Ok(o) if o.status.success() => "cc",
            _ => {
                eprintln!("no C compiler; skipping emitted-kernel correctness check");
                return;
            }
        };
        let hw = HardwareModel::detect_cached().clone();
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("bench/generated/autotune");
        std::fs::create_dir_all(&dir).unwrap();

        let kernels = ["copy", "strided_copy", "transpose", "gemm"];
        let kinds = [
            TransformKind::Baseline,
            TransformKind::Tiling,
            TransformKind::Simd,
            TransformKind::TiledSimd,
            TransformKind::Parallel,
            TransformKind::TiledParallel,
            TransformKind::SimdParallel,
            TransformKind::Full,
        ];
        let mut checked = 0usize;
        for kernel in kernels {
            let loop_ir = loop_ir_from_analysis(&bench_analysis(kernel), kernel).unwrap();
            for kind in kinds {
                let simd_opt = match kind {
                    TransformKind::Simd
                    | TransformKind::TiledSimd
                    | TransformKind::SimdParallel
                    | TransformKind::Full => Some(256),
                    _ => None,
                };
                let params = params_for_kind(kind, &loop_ir, &hw, simd_opt, None);
                let code = emit_kernel(&loop_ir, &params, kind);
                let source = format!("{}\n{}", code.source, correctness_driver(kernel));

                let stem = format!("correct_{}_{:?}", kernel, kind);
                let src_path = dir.join(format!("{}.c", stem));
                let bin_path = dir.join(&stem);
                std::fs::write(&src_path, &source).unwrap();

                let mut cmd = std::process::Command::new(cc);
                cmd.arg("-O2")
                    .arg("-std=c11")
                    .arg("-march=native")
                    .arg("-o")
                    .arg(&bin_path)
                    .arg(&src_path)
                    .arg("-lm");
                if params.simd_width >= 256 {
                    cmd.arg("-mavx2");
                } else if params.simd_width >= 128 {
                    cmd.arg("-mavx");
                }
                if params.thread_count > 1 {
                    cmd.arg("-fopenmp");
                }
                let out = cmd.output().expect("compile invocation");
                assert!(
                    out.status.success(),
                    "{} ({:?}) failed to compile: {}",
                    kernel,
                    kind,
                    String::from_utf8_lossy(&out.stderr)
                );

                let run = std::process::Command::new(&bin_path)
                    .output()
                    .expect("run invocation");
                let stdout = String::from_utf8_lossy(&run.stdout);
                assert!(
                    run.status.success() && stdout.starts_with("OK"),
                    "{} ({:?}) computed the wrong result: {}",
                    kernel,
                    kind,
                    stdout.trim()
                );
                checked += 1;
            }
        }
        assert_eq!(checked, 32, "4 kernels x 8 transform kinds");
    }

    /// A `DependenceAnalysis` for the bench-style kernel names.
    fn bench_analysis(kernel: &str) -> DependenceAnalysis {
        DependenceAnalysis {
            loop_hash: format!("{}_test", kernel),
            edges: vec![],
            loop_kind: LoopKind::Doall,
            reductions: vec![],
            recurrences: vec![],
            alias_info: crate::layer1::types::AliasInfo {
                may_alias: vec![],
                must_alias: vec![],
                no_alias: vec![],
                disjoint_arrays: vec![],
            },
            effect_summary: crate::layer1::types::EffectSummary {
                reads: vec![],
                writes: vec![],
                allocates: vec![],
                throws: false,
                blocks: false,
                atomic: false,
                io: false,
                unknown: false,
            },
            cross_loop_deps: vec![],
            non_affine_deps: vec![],
        }
    }

    /// A `main()` that runs the kernel on deterministic data and compares
    /// against the brute-force reference, printing `OK <maxerr>` or
    /// `MISMATCH <maxerr>`. Sizes are deliberately not multiples of the SIMD
    /// width so the scalar tails are exercised too.
    fn correctness_driver(kernel: &str) -> String {
        let body = match kernel {
            "copy" => r#"
int main(void) {
    const long n = 37;
    double *a = malloc(n * sizeof(double));
    double *b = malloc(n * sizeof(double));
    for (long i = 0; i < n; i++) { a[i] = 0.25 + (double)(i % 7) * 0.5; b[i] = -1.0; }
    kernel_copy(a, b, n);
    double maxerr = 0.0;
    for (long i = 0; i < n; i++) {
        double e = fabs(b[i] - a[i]);
        if (e > maxerr) maxerr = e;
    }
    printf(maxerr < 1e-12 ? "OK %g\n" : "MISMATCH %g\n", maxerr);
    return maxerr < 1e-12 ? 0 : 1;
}
"#,
            "strided_copy" => r#"
int main(void) {
    const long n = 37, stride = 4;
    double *a = malloc(n * stride * sizeof(double));
    double *b = malloc(n * sizeof(double));
    for (long i = 0; i < n * stride; i++) a[i] = 0.125 + (double)(i % 11) * 0.25;
    for (long i = 0; i < n; i++) b[i] = -1.0;
    kernel_strided_copy(a, b, n, stride);
    double maxerr = 0.0;
    for (long i = 0; i < n; i++) {
        double e = fabs(b[i] - a[i * stride]);
        if (e > maxerr) maxerr = e;
    }
    printf(maxerr < 1e-12 ? "OK %g\n" : "MISMATCH %g\n", maxerr);
    return maxerr < 1e-12 ? 0 : 1;
}
"#,
            "transpose" => r#"
int main(void) {
    const long rows = 5, cols = 7;
    double *a = malloc(rows * cols * sizeof(double));
    double *b = malloc(rows * cols * sizeof(double));
    double *r = malloc(rows * cols * sizeof(double));
    for (long i = 0; i < rows * cols; i++) { a[i] = 0.5 + (double)(i % 13) * 0.125; b[i] = -1.0; r[i] = 0.0; }
    kernel_transpose(a, b, rows, cols);
    for (long i = 0; i < rows; i++)
        for (long j = 0; j < cols; j++)
            r[j * rows + i] = a[i * cols + j];
    double maxerr = 0.0;
    for (long i = 0; i < rows * cols; i++) {
        double e = fabs(b[i] - r[i]);
        if (e > maxerr) maxerr = e;
    }
    printf(maxerr < 1e-12 ? "OK %g\n" : "MISMATCH %g\n", maxerr);
    return maxerr < 1e-12 ? 0 : 1;
}
"#,
            "gemm" => r#"
int main(void) {
    const long M = 10, N = 10, K = 10;
    double *A = malloc(M * K * sizeof(double));
    double *B = malloc(K * N * sizeof(double));
    double *C = malloc(M * N * sizeof(double));
    double *R = malloc(M * N * sizeof(double));
    for (long i = 0; i < M * K; i++) A[i] = 0.1 + (double)(i % 5) * 0.25;
    for (long i = 0; i < K * N; i++) B[i] = 0.2 + (double)(i % 3) * 0.5;
    for (long i = 0; i < M * N; i++) { C[i] = 0.0; R[i] = 0.0; }
    kernel_gemm(A, B, C, M, N, K);
    for (long i = 0; i < M; i++)
        for (long j = 0; j < N; j++) {
            double s = 0.0;
            for (long k = 0; k < K; k++) s += A[i * K + k] * B[k * N + j];
            R[i * N + j] = s;
        }
    double maxerr = 0.0;
    for (long i = 0; i < M * N; i++) {
        double e = fabs(C[i] - R[i]);
        if (e > maxerr) maxerr = e;
    }
    printf(maxerr < 1e-9 ? "OK %g\n" : "MISMATCH %g\n", maxerr);
    return maxerr < 1e-9 ? 0 : 1;
}
"#,
            _ => "int main(void) { return 2; }\n",
        };
        format!(
            "#include <stdio.h>\n#include <stdlib.h>\n#include <math.h>\n{}",
            body
        )
    }


    // ---- Element-type-aware generic SIMD emission (BUG 1) ----------------
    //
    // The generic SIMD path hardcoded the packed-DOUBLE intrinsic family and
    // `simd_factor = simd_width / 64` for every element size. For 8-byte
    // elements that is right; for 4-byte elements it is numerically wrong (a
    // double add over float bits), and for 1/2-byte elements each vector
    // step touches `simd_width / 8` BYTES while the IV advances
    // `simd_width / 64` ELEMENTS — past the end of the buffer. Both
    // real-program studies hit it: zlib's `Bytef` copies
    // (docs/rlv/zlib.md §8.1: "READ of size 16 ... 0 bytes after 258-byte
    // region") and klib khash's `khint32_t` axpy (docs/rlv/khash.md §4.1:
    // heap corruption). The tests below pin the element-type matrix, the
    // bitwise correctness of every supported pair, the sound refusal of
    // every unsupported one, and an ASAN-clean run over exact-size buffers.

    /// An `m0::ir::Access` with an explicit element size (the shared
    /// [`m0_access`] helper pins `elem_size: 8`).
    fn m0_access_es(
        kind: m0::ir::AccessKind,
        base: &str,
        index: Vec<i64>,
        offset: i64,
        elem_size: i64,
    ) -> m0::ir::Access {
        let mut a = m0_access(kind, base, index, offset);
        a.elem_size = elem_size;
        a
    }

    /// The emitted signature of a 1-D generic kernel — built by the test so
    /// a driver/signature mismatch fails loudly instead of at link time.
    fn generic_1d_signature(c_type: &str, inputs: &[&str], outputs: &[&str]) -> String {
        let mut params: Vec<String> = inputs
            .iter()
            .map(|a| format!("const {} *restrict {}", c_type, a))
            .collect();
        params.extend(outputs.iter().map(|a| format!("{} *restrict {}", c_type, a)));
        params.push("long n_i".to_string());
        format!("void kernel_m0_generic({})", params.join(", "))
    }

    /// A 1-D generic-kernel driver: runs the candidate, runs the same
    /// statements as a scalar reference on separate buffers, and compares
    /// every output BITWISE (`memcmp`). Prints `OK` / `MISMATCH <array>[i]`
    /// and exits 0 / 1 (3 on allocation failure).
    ///
    /// `slack` is the per-array headroom beyond `n` — what an offset access
    /// (`b[i + 2]`) needs. The ASAN checks pass the exact footprint so any
    /// over-read or over-write lands in a redzone; every buffer is freed so
    /// LeakSanitizer stays quiet.
    fn generic_1d_driver(
        c_type: &str,
        n: i64,
        inputs: &[&str],
        outputs: &[&str],
        ref_body: &str,
        slack: i64,
    ) -> String {
        let arrays: Vec<&str> = inputs.iter().chain(outputs.iter()).copied().collect();
        let total = n + slack;
        let (pattern, sentinel) = match c_type {
            "double" | "float" => ("0.5 + (double)(i % 5) * 0.25".to_string(), "-9999.5".to_string()),
            other => (format!("({})(i % 7)", other), "-1".to_string()),
        };

        let mut decls = String::new();
        let mut guard = Vec::new();
        let mut init = String::new();
        let mut frees = String::new();
        for a in &arrays {
            decls.push_str(&format!(
                "    {t} *{a} = ({t}*)malloc((size_t){tot} * sizeof({t}));\n    {t} *r_{a} = ({t}*)malloc((size_t){tot} * sizeof({t}));\n",
                t = c_type,
                a = a,
                tot = total
            ));
            guard.push(format!("!{a} || !r_{a}", a = a));
            let v = if inputs.contains(a) { pattern.clone() } else { sentinel.clone() };
            init.push_str(&format!(
                "        for (long i = 0; i < {tot}; i++) {{ {a}[i] = r_{a}[i] = {v}; }}\n",
                tot = total,
                a = a,
                v = v
            ));
            frees.push_str(&format!("    free({a}); free(r_{a});\n", a = a));
        }

        // The reference statement over the r_-prefixed buffers: every array
        // access is `name[...]`, so replacing `name[` is unambiguous.
        let mut ref_body_r = ref_body.to_string();
        for a in &arrays {
            ref_body_r = ref_body_r.replace(&format!("{}[", a), &format!("r_{}[", a));
        }

        let mut call_args: Vec<String> = inputs.iter().map(|a| a.to_string()).collect();
        call_args.extend(outputs.iter().map(|a| a.to_string()));

        let mut compare = String::new();
        for a in outputs {
            compare.push_str(&format!(
                "    for (long i = 0; i < {tot}; i++) {{\n        if (memcmp(&{a}[i], &r_{a}[i], sizeof({t})) != 0) {{ printf(\"MISMATCH {a}[%ld]\\n\", i); return 1; }}\n    }}\n",
                tot = total,
                a = a,
                t = c_type
            ));
        }

        format!(
            r#"#include <stdio.h>
#include <stdlib.h>
#include <string.h>

{decl};
int main(void) {{
    const long N = {n}L;
    const long TOTAL = {tot}L;
{decls}    if ({guard}) {{ printf("ALLOC_FAIL\n"); return 3; }}
{init}    kernel_m0_generic({call}, N);
    for (long i = 0; i < N; i++) {{ {ref_r} }}
{compare}    printf("OK\n");
{frees}    return 0;
}}
"#,
            decl = generic_1d_signature(c_type, inputs, outputs),
            n = n,
            tot = total,
            decls = decls,
            guard = guard.join(" || "),
            init = init,
            call = call_args.join(", "),
            ref_r = ref_body_r,
            compare = compare,
            frees = frees
        )
    }

    /// Compile `source` + `driver` with `cc`, run the binary, and return
    /// `(stdout, stderr, exited_zero)`. Unlike [`run_generic_kernel`] the
    /// exit status is reported, so an ASAN abort (non-zero exit plus a
    /// report on stderr) is assertable.
    fn compile_run_generic(
        stem: &str,
        source: &str,
        driver: &str,
        extra: &[&str],
    ) -> (String, String, bool) {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("bench/generated/autotune");
        std::fs::create_dir_all(&dir).unwrap();
        let src_path = dir.join(format!("{}.c", stem));
        let bin_path = dir.join(stem);
        std::fs::write(&src_path, format!("{}\n{}", source, driver)).unwrap();
        let mut cmd = std::process::Command::new("cc");
        cmd.arg("-O2")
            .arg("-std=c11")
            .arg("-march=native")
            .arg("-o")
            .arg(&bin_path)
            .arg(&src_path)
            .arg("-lm");
        for e in extra {
            cmd.arg(e);
        }
        let out = cmd.output().expect("compile invocation");
        assert!(
            out.status.success(),
            "{} failed to compile: {}",
            stem,
            String::from_utf8_lossy(&out.stderr)
        );
        let run = std::process::Command::new(&bin_path).output().expect("run invocation");
        (
            String::from_utf8_lossy(&run.stdout).to_string(),
            String::from_utf8_lossy(&run.stderr).to_string(),
            run.status.success(),
        )
    }

    /// The per-width ISA flag, mirroring `compiler_flags`.
    fn width_flags(w: usize) -> Vec<&'static str> {
        match w {
            512 => vec!["-mavx512f"],
            256 => vec!["-mavx2"],
            128 => vec!["-mavx"],
            _ => vec![],
        }
    }

    /// The widest vector the HOST can execute. The emitter and its catalog are
    /// hardware-width-agnostic (they emit for 128/256/512 on request), but a
    /// binary compiled with `-mavx512f` dies with SIGILL on a machine without
    /// AVX-512. The source-level assertions run for every width regardless;
    /// only the *execution* is gated on what this CPU can run.
    fn host_max_simd_width() -> usize {
        crate::layer3::HardwareModel::detect_cached()
            .simd
            .max_vector_width_bits
    }

    /// The three no-auto-vectorize flags, so a scalar reference (and a
    /// degraded baseline candidate) stays scalar — the autotuner's policy.
    const NO_AUTOVEC: [&str; 3] = [
        "-fno-tree-vectorize",
        "-fno-tree-slp-vectorize",
        "-fno-tree-loop-distribute-patterns",
    ];

    #[test]
    fn test_generic_simd_intrinsic_matrix_is_element_type_correct() {
        // 8-byte elements: the packed-double family at every width, with the
        // historical factor `simd_width / 64`.
        for (w, lanes, vt, ld, st, add, mul, zero) in [
            (
                128usize,
                2usize,
                "__m128d",
                "_mm_loadu_pd",
                "_mm_storeu_pd",
                "_mm_add_pd",
                "_mm_mul_pd",
                "_mm_setzero_pd",
            ),
            (
                256,
                4,
                "__m256d",
                "_mm256_loadu_pd",
                "_mm256_storeu_pd",
                "_mm256_add_pd",
                "_mm256_mul_pd",
                "_mm256_setzero_pd",
            ),
            (
                512,
                8,
                "__m512d",
                "_mm512_loadu_pd",
                "_mm512_storeu_pd",
                "_mm512_add_pd",
                "_mm512_mul_pd",
                "_mm512_setzero_pd",
            ),
        ] {
            let i = generic_simd_intrinsics(w, "double").expect("double is supported at every width");
            assert_eq!(
                (i.lanes, i.vec_type, i.load, i.store, i.add, i.mul, i.setzero, i.int_ptr),
                (lanes, vt, ld, st, Some(add), Some(mul), zero, false),
                "double @ {}",
                w
            );
        }
        // 4-byte elements: the packed-single family, factor `simd_width / 32`.
        for (w, lanes, vt, ld, st, add, mul, zero) in [
            (128usize, 4usize, "__m128", "_mm_loadu_ps", "_mm_storeu_ps", "_mm_add_ps", "_mm_mul_ps", "_mm_setzero_ps"),
            (256, 8, "__m256", "_mm256_loadu_ps", "_mm256_storeu_ps", "_mm256_add_ps", "_mm256_mul_ps", "_mm256_setzero_ps"),
            (512, 16, "__m512", "_mm512_loadu_ps", "_mm512_storeu_ps", "_mm512_add_ps", "_mm512_mul_ps", "_mm512_setzero_ps"),
        ] {
            let i = generic_simd_intrinsics(w, "float").expect("float is supported at every width");
            assert_eq!(
                (i.lanes, i.vec_type, i.load, i.store, i.add, i.mul, i.setzero, i.int_ptr),
                (lanes, vt, ld, st, Some(add), Some(mul), zero, false),
                "float @ {}",
                w
            );
        }
        // 2-byte elements: integer load/store + epi16 arithmetic at 128/256
        // (SSE2 / AVX2); at 512 the epi16 arithmetic needs AVX-512BW, which
        // the emitted `__AVX512F__` guard does not cover, so only the
        // AVX-512F load/store pair is offered.
        for (w, lanes, vt, ld, st, add, mul, zero) in [
            (128usize, 8usize, "__m128i", "_mm_loadu_si128", "_mm_storeu_si128", Some("_mm_add_epi16"), Some("_mm_mullo_epi16"), "_mm_setzero_si128"),
            (256, 16, "__m256i", "_mm256_loadu_si256", "_mm256_storeu_si256", Some("_mm256_add_epi16"), Some("_mm256_mullo_epi16"), "_mm256_setzero_si256"),
            (512, 32, "__m512i", "_mm512_loadu_si512", "_mm512_storeu_si512", None, None, "_mm512_setzero_si512"),
        ] {
            let i = generic_simd_intrinsics(w, "short").expect("short is supported at every width");
            assert_eq!(
                (i.lanes, i.vec_type, i.load, i.store, i.add, i.mul, i.setzero, i.int_ptr),
                (lanes, vt, ld, st, add, mul, zero, true),
                "short @ {}",
                w
            );
        }
        // 1-byte elements: integer load/store + epi8 add at 128/256. No
        // 8-bit vector multiply exists at ANY width, and the 512-bit epi8
        // add needs AVX-512BW — so `mul` is always None and `add` is None
        // at 512.
        for (w, lanes, vt, ld, st, add, mul, zero) in [
            (128usize, 16usize, "__m128i", "_mm_loadu_si128", "_mm_storeu_si128", Some("_mm_add_epi8"), None, "_mm_setzero_si128"),
            (256, 32, "__m256i", "_mm256_loadu_si256", "_mm256_storeu_si256", Some("_mm256_add_epi8"), None, "_mm256_setzero_si256"),
            (512, 64, "__m512i", "_mm512_loadu_si512", "_mm512_storeu_si512", None, None, "_mm512_setzero_si512"),
        ] {
            let i = generic_simd_intrinsics(w, "char").expect("char is supported at every width");
            assert_eq!(
                (i.lanes, i.vec_type, i.load, i.store, i.add, i.mul, i.setzero, i.int_ptr),
                (lanes, vt, ld, st, add, mul, zero, true),
                "char @ {}",
                w
            );
        }
        // THE invariant of the fix: for every supported pair one vector step
        // touches exactly `simd_width / 8` bytes and advances the IV by that
        // many ELEMENTS — never `simd_width / 64` elements of a smaller type.
        for (et, es) in [("double", 8usize), ("float", 4), ("short", 2), ("char", 1)] {
            for w in [128usize, 256, 512] {
                let i = generic_simd_intrinsics(w, et).expect("supported pair");
                assert_eq!(
                    i.lanes * es * 8,
                    w,
                    "{} @ {}: one vector step must touch exactly {} bytes",
                    et,
                    w,
                    w / 8
                );
            }
        }
        // Unsupported widths and element types the lowering never produces
        // are None — refusing is sound, emitting wrong code is not.
        assert!(generic_simd_intrinsics(64, "double").is_none());
        assert!(generic_simd_intrinsics(1024, "double").is_none());
        assert!(generic_simd_intrinsics(256, "int").is_none());
        assert!(generic_simd_intrinsics(0, "char").is_none());
    }

    #[test]
    fn test_generic_simd_plan_refuses_unsound_combinations() {
        let copy = |es: i64, base_w: &str, base_r: &str| {
            m0_loop(
                1,
                vec![m0::ir::IV::new("i", 0, 64, 1)],
                vec![
                    m0_access_es(m0::ir::AccessKind::Write, base_w, vec![1], 0, es),
                    m0_access_es(m0::ir::AccessKind::Read, base_r, vec![1], 0, es),
                ],
            )
        };
        let axpy = |es: i64| {
            m0_loop(
                1,
                vec![m0::ir::IV::new("i", 0, 64, 1)],
                vec![
                    m0_access_es(m0::ir::AccessKind::Write, "w", vec![1], 0, es),
                    m0_access_es(m0::ir::AccessKind::Read, "x", vec![1], 0, es),
                    m0_access_es(m0::ir::AccessKind::Read, "y", vec![1], 0, es),
                ],
            )
        };
        let spec_of = |loop_: &m0::ir::Loop| kernel_spec(&loop_ir_from_m0(loop_).expect("lowers"));

        // A copy (one read, no operator) vectorizes at every width for every
        // element size — the load/store pair is AVX-512F at 512.
        for (es, ct) in [(1i64, "char"), (2, "short"), (4, "float"), (8, "double")] {
            let spec = spec_of(&copy(es, "out", "from"));
            for w in [128usize, 256, 512] {
                assert!(
                    generic_simd_plan(&spec, w).is_some(),
                    "{} copy @ {} must have a SIMD plan",
                    ct,
                    w
                );
            }
        }
        // An add body: 1/2-byte elements only at 128/256 (the 512-bit integer
        // add needs AVX-512BW); 4/8-byte at every width.
        for (es, ct, widths) in [
            (1i64, "char", vec![128usize, 256]),
            (2, "short", vec![128, 256]),
            (4, "float", vec![128, 256, 512]),
            (8, "double", vec![128, 256, 512]),
        ] {
            let spec = spec_of(&axpy(es));
            for w in [128usize, 256, 512] {
                let have = generic_simd_plan(&spec, w).is_some();
                assert_eq!(
                    have,
                    widths.contains(&w),
                    "{} add @ {}: plan presence must match the matrix",
                    ct,
                    w
                );
            }
        }
        // A multiply body over 1-byte elements: no 8-bit vector multiply
        // exists at any width, so it is refused everywhere (the emitter
        // degrades to the scalar baseline rather than guessing).
        let mul_spec = {
            let stmts = vec![GenericStmt {
                write: GenericAccess {
                    base: "w".into(),
                    is_write: true,
                    index_expr: "i".into(),
                    innermost_coeff: 1,
                    is_unit_stride: true,
                },
                reads: vec![
                    GenericAccess {
                        base: "x".into(),
                        is_write: false,
                        index_expr: "i".into(),
                        innermost_coeff: 1,
                        is_unit_stride: true,
                    },
                    GenericAccess {
                        base: "y".into(),
                        is_write: false,
                        index_expr: "i".into(),
                        innermost_coeff: 1,
                        is_unit_stride: true,
                    },
                ],
                op: GenericBinOp::Mul,
            }];
            let info = GenericLoopInfo::new(stmts, vec!["n_i".into()], "char".into());
            kernel_spec(&LoopIR {
                name: "m0_generic".into(),
                depth: 1,
                ivs: vec![IVInfo { name: "i".into(), lower: 0, upper: 64, step: 1 }],
                body: "w[i] = x[i] * y[i];".into(),
                arrays: vec![
                    ArraySpec { name: "x".into(), dimensions: vec![], element_type: "char".into(), is_restrict: true },
                    ArraySpec { name: "y".into(), dimensions: vec![], element_type: "char".into(), is_restrict: true },
                    ArraySpec { name: "w".into(), dimensions: vec![], element_type: "char".into(), is_restrict: true },
                ],
                generic: Some(info),
                loop_kind: LoopKind::Doall,
            })
        };
        for w in [128usize, 256, 512] {
            assert!(
                generic_simd_plan(&mul_spec, w).is_none(),
                "a char multiply has no vector intrinsic at any width"
            );
        }
        // A non-unit innermost stride is refused at every width (a gather is
        // never guessed) — including for 8-byte elements.
        let strided = m0_loop(
            1,
            vec![m0::ir::IV::new("i", 0, 64, 1)],
            vec![
                m0_access(m0::ir::AccessKind::Write, "b", vec![2], 0),
                m0_access(m0::ir::AccessKind::Read, "a", vec![2], 0),
            ],
        );
        let strided_spec = spec_of(&strided);
        for w in [128usize, 256, 512] {
            assert!(generic_simd_plan(&strided_spec, w).is_none());
        }
    }

    /// One (element size, body shape) case for the correctness sweep.
    struct EsCase {
        label: &'static str,
        elem_size: i64,
        c_type: &'static str,
        inputs: Vec<&'static str>,
        outputs: Vec<&'static str>,
        accesses: Vec<m0::ir::Access>,
        ref_body: &'static str,
        /// The SIMD widths the matrix must support for this case; every
        /// other width must degrade to the scalar baseline.
        supported: Vec<usize>,
        /// Per-array headroom beyond `n` (what offset accesses need).
        slack: i64,
    }

    /// The correctness sweep's cases: every element size the lowering
    /// produces (1, 2, 4, 8 bytes) x copy and add bodies, plus a
    /// multi-access body with per-access offsets. The sweep runs at
    /// `n = 37` (prime, so no lane count divides it and every scalar tail
    /// runs).
    fn es_cases() -> Vec<EsCase> {
        vec![
            EsCase {
                label: "char_copy",
                elem_size: 1,
                c_type: "char",
                inputs: vec!["from"],
                outputs: vec!["out"],
                accesses: vec![
                    m0_access_es(m0::ir::AccessKind::Write, "out", vec![1], 0, 1),
                    m0_access_es(m0::ir::AccessKind::Read, "from", vec![1], 0, 1),
                ],
                ref_body: "out[i] = from[i];",
                supported: vec![128, 256, 512],
                slack: 0,
            },
            EsCase {
                label: "short_copy",
                elem_size: 2,
                c_type: "short",
                inputs: vec!["from"],
                outputs: vec!["out"],
                accesses: vec![
                    m0_access_es(m0::ir::AccessKind::Write, "out", vec![1], 0, 2),
                    m0_access_es(m0::ir::AccessKind::Read, "from", vec![1], 0, 2),
                ],
                ref_body: "out[i] = from[i];",
                supported: vec![128, 256, 512],
                slack: 0,
            },
            EsCase {
                label: "float_copy",
                elem_size: 4,
                c_type: "float",
                inputs: vec!["from"],
                outputs: vec!["out"],
                accesses: vec![
                    m0_access_es(m0::ir::AccessKind::Write, "out", vec![1], 0, 4),
                    m0_access_es(m0::ir::AccessKind::Read, "from", vec![1], 0, 4),
                ],
                ref_body: "out[i] = from[i];",
                supported: vec![128, 256, 512],
                slack: 0,
            },
            EsCase {
                label: "double_copy",
                elem_size: 8,
                c_type: "double",
                inputs: vec!["from"],
                outputs: vec!["out"],
                accesses: vec![
                    m0_access(m0::ir::AccessKind::Write, "out", vec![1], 0),
                    m0_access(m0::ir::AccessKind::Read, "from", vec![1], 0),
                ],
                ref_body: "out[i] = from[i];",
                supported: vec![128, 256, 512],
                slack: 0,
            },
            EsCase {
                label: "char_add",
                elem_size: 1,
                c_type: "char",
                inputs: vec!["x", "y"],
                outputs: vec!["w"],
                accesses: vec![
                    m0_access_es(m0::ir::AccessKind::Write, "w", vec![1], 0, 1),
                    m0_access_es(m0::ir::AccessKind::Read, "x", vec![1], 0, 1),
                    m0_access_es(m0::ir::AccessKind::Read, "y", vec![1], 0, 1),
                ],
                ref_body: "w[i] = x[i] + y[i];",
                supported: vec![128, 256],
                slack: 0,
            },
            EsCase {
                label: "short_add",
                elem_size: 2,
                c_type: "short",
                inputs: vec!["x", "y"],
                outputs: vec!["w"],
                accesses: vec![
                    m0_access_es(m0::ir::AccessKind::Write, "w", vec![1], 0, 2),
                    m0_access_es(m0::ir::AccessKind::Read, "x", vec![1], 0, 2),
                    m0_access_es(m0::ir::AccessKind::Read, "y", vec![1], 0, 2),
                ],
                ref_body: "w[i] = x[i] + y[i];",
                supported: vec![128, 256],
                slack: 0,
            },
            EsCase {
                label: "float_add",
                elem_size: 4,
                c_type: "float",
                inputs: vec!["x", "y"],
                outputs: vec!["w"],
                accesses: vec![
                    m0_access_es(m0::ir::AccessKind::Write, "w", vec![1], 0, 4),
                    m0_access_es(m0::ir::AccessKind::Read, "x", vec![1], 0, 4),
                    m0_access_es(m0::ir::AccessKind::Read, "y", vec![1], 0, 4),
                ],
                ref_body: "w[i] = x[i] + y[i];",
                supported: vec![128, 256, 512],
                slack: 0,
            },
            EsCase {
                label: "double_add",
                elem_size: 8,
                c_type: "double",
                inputs: vec!["x", "y"],
                outputs: vec!["w"],
                accesses: vec![
                    m0_access(m0::ir::AccessKind::Write, "w", vec![1], 0),
                    m0_access(m0::ir::AccessKind::Read, "x", vec![1], 0),
                    m0_access(m0::ir::AccessKind::Read, "y", vec![1], 0),
                ],
                ref_body: "w[i] = x[i] + y[i];",
                supported: vec![128, 256, 512],
                slack: 0,
            },
            // A multi-access body with per-access offsets — the shape of
            // zlib's inftrees offs loop (read offs[i+1], write offs[i+2],
            // read count[i+1]), with the write to a write-only array so the
            // loop is Doall and vectorizing it is legal.
            EsCase {
                label: "double_offset_multi",
                elem_size: 8,
                c_type: "double",
                inputs: vec!["a", "c"],
                outputs: vec!["b"],
                accesses: vec![
                    m0_access(m0::ir::AccessKind::Read, "a", vec![1], 1),
                    m0_access(m0::ir::AccessKind::Write, "b", vec![1], 2),
                    m0_access(m0::ir::AccessKind::Read, "c", vec![1], 1),
                ],
                ref_body: "b[i + 2] = a[i + 1] + c[i + 1];",
                supported: vec![128, 256, 512],
                slack: 2,
            },
        ]
    }

    #[test]
    fn test_generic_simd_every_element_size_computes_correct_results() {
        // BUG 1 end-to-end: for every (element size, width) pair the matrix
        // supports, the emitted Simd candidate must compile, run, and be
        // BITWISE identical to the scalar reference; every pair it refuses
        // must degrade to the scalar baseline (also bitwise, just not
        // vectorized). A wrong-factor emission (the seeded-bug check) fails
        // here as a MISMATCH or a crash.
        match std::process::Command::new("cc").arg("--version").output() {
            Ok(o) if o.status.success() => {}
            _ => {
                eprintln!("no C compiler; skipping element-size SIMD correctness check");
                return;
            }
        }
        let n = 37i64;
        for case in es_cases() {
            let loop_ = m0_loop(
                1,
                vec![m0::ir::IV::new("i", 0, n, 1)],
                case.accesses.clone(),
            );
            let ir = loop_ir_from_m0_with_kind(&loop_, LoopKind::Doall)
                .unwrap_or_else(|e| panic!("{} should lower: {}", case.label, e));
            let sig = generic_1d_signature(case.c_type, &case.inputs, &case.outputs);
            let driver = generic_1d_driver(
                case.c_type,
                n,
                &case.inputs,
                &case.outputs,
                case.ref_body,
                case.slack,
            );

            for w in [128usize, 256, 512] {
                let simd = emit_simd(&ir, w);
                assert!(
                    simd.source.contains(&sig),
                    "{} @ {}: emitted signature must match the driver:\n{}",
                    case.label,
                    w,
                    simd.source
                );
                let mut flags = width_flags(w);
                flags.extend_from_slice(&NO_AUTOVEC);
                if case.supported.contains(&w) {
                    let intrin = generic_simd_intrinsics(w, case.c_type)
                        .unwrap_or_else(|| panic!("{} @ {} must be supported", case.label, w));
                    assert!(
                        simd.source.contains(intrin.load),
                        "{} @ {}: expected {} in\n{}",
                        case.label,
                        w,
                        intrin.load,
                        simd.source
                    );
                    assert!(
                        simd.source.contains(intrin.store),
                        "{} @ {}: expected {} in\n{}",
                        case.label,
                        w,
                        intrin.store,
                        simd.source
                    );
                    // The factor is asserted against the INDEPENDENT
                    // invariant `width / (elem_size * 8)` — not against the
                    // function under test — so a seeded wrong factor (the
                    // original `simd_width / 64`) fails here.
                    let expect_lanes = w / (case.elem_size as usize * 8);
                    assert_eq!(intrin.lanes, expect_lanes);
                    assert!(
                        simd.source.contains(&format!("i += {}", expect_lanes)),
                        "{} @ {}: the SIMD factor must be {} elements ({} bytes per step), \
                         not simd_width/64:\n{}",
                        case.label,
                        w,
                        expect_lanes,
                        w / 8,
                        simd.source
                    );
                    if case.elem_size != 8 {
                        assert!(
                            !simd.source.contains("_pd"),
                            "{} @ {}: a {}-byte element must not use the packed-double family:\n{}",
                            case.label,
                            w,
                            case.elem_size,
                            simd.source
                        );
                    }
                } else {
                    assert!(
                        !simd.source.contains("_mm"),
                        "{} @ {}: an unsupported (element size, width) pair must degrade to the \
                         scalar baseline, not emit intrinsics:\n{}",
                        case.label,
                        w,
                        simd.source
                    );
                }
                if w > host_max_simd_width() {
                    eprintln!(
                        "{} @ {}: emitted source verified; execution skipped (this host's \
                         widest executable vector is {} bits)",
                        case.label,
                        w,
                        host_max_simd_width()
                    );
                    continue;
                }
                let (stdout, stderr, ok) = compile_run_generic(
                    &format!("es_{}_{}", case.label, w),
                    &simd.source,
                    &driver,
                    &flags,
                );
                assert!(
                    ok && stdout.starts_with("OK"),
                    "{} @ {} ({}): wrong result (exited_ok={}): {}{}",
                    case.label,
                    w,
                    if case.supported.contains(&w) { "vectorized" } else { "degraded" },
                    ok,
                    stdout.trim(),
                    stderr.trim()
                );
            }
        }
    }

    #[test]
    fn test_generic_tiled_simd_every_element_size_computes_correct_results() {
        // The tiled-SIMD nest shares the intrinsic set: spot-check one case
        // per element size (tile 64 so the vector loop runs before the
        // clamped tile end).
        match std::process::Command::new("cc").arg("--version").output() {
            Ok(o) if o.status.success() => {}
            _ => {
                eprintln!("no C compiler; skipping tiled element-size SIMD correctness check");
                return;
            }
        }
        let n = 37i64;
        let spot = ["char_copy", "short_copy", "float_add", "double_offset_multi"];
        for case in es_cases().into_iter().filter(|c| spot.contains(&c.label)) {
            let loop_ = m0_loop(
                1,
                vec![m0::ir::IV::new("i", 0, n, 1)],
                case.accesses.clone(),
            );
            let ir = loop_ir_from_m0_with_kind(&loop_, LoopKind::Doall)
                .unwrap_or_else(|e| panic!("{} should lower: {}", case.label, e));
            let params = TransformParams {
                tile_sizes: vec![64],
                simd_width: 256,
                thread_count: 1,
                tile_level: 0,
                use_openmp: false,
                use_intrinsics: true,
                prefetch_distance: None,
                omp_schedule: None,
            };
            let tiled = emit_kernel(&ir, &params, TransformKind::TiledSimd);
            let intrin = generic_simd_intrinsics(256, case.c_type).expect("supported at 256");
            assert!(
                tiled.source.contains(intrin.load),
                "{}: tiled SIMD must use {}:\n{}",
                case.label,
                intrin.load,
                tiled.source
            );
            assert!(
                tiled.source.contains(&format!("i += {}", intrin.lanes)),
                "{}: tiled SIMD factor must be {} elements:\n{}",
                case.label,
                intrin.lanes,
                tiled.source
            );
            let driver = generic_1d_driver(
                case.c_type,
                n,
                &case.inputs,
                &case.outputs,
                case.ref_body,
                case.slack,
            );
            let mut flags = width_flags(256);
            flags.extend_from_slice(&NO_AUTOVEC);
            let (stdout, stderr, ok) =
                compile_run_generic(&format!("es_tiled_{}", case.label), &tiled.source, &driver, &flags);
            assert!(
                ok && stdout.starts_with("OK"),
                "{} tiled SIMD: wrong result (exited_ok={}): {}{}",
                case.label,
                ok,
                stdout.trim(),
                stderr.trim()
            );
        }
    }

    #[test]
    fn test_generic_simd_char_and_float_candidates_are_asan_clean() {
        // The exact repro of BUG 1, under AddressSanitizer. With the old
        // packed-double emission:
        // * a char loop read 32 bytes per 4-element step — ASAN:
        //   "READ of size 16 ... 0 bytes after 258-byte region"
        //   (docs/rlv/zlib.md §8.1, zlib's inffast byte copy);
        // * a float loop wrote 16 bytes past a 4n-byte array — heap
        //   corruption (docs/rlv/khash.md §4.1, klib khash's axpy).
        // The candidates below are compiled with -fsanitize=address over
        // EXACT-SIZE heap buffers (n = 258 for the char copy — zlib's
        // MAX_MATCH), so any over-read or over-write aborts the run.
        match std::process::Command::new("cc").arg("--version").output() {
            Ok(o) if o.status.success() => {}
            _ => {
                eprintln!("no C compiler; skipping ASAN check");
                return;
            }
        }
        // Probe the ASAN toolchain; skip (never fail) on a host without it.
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("bench/generated/autotune");
        std::fs::create_dir_all(&dir).unwrap();
        let probe_src = dir.join("asan_probe.c");
        let probe_bin = dir.join("asan_probe");
        std::fs::write(&probe_src, "int main(void){return 0;}\n").unwrap();
        let built = std::process::Command::new("cc")
            .arg("-fsanitize=address")
            .arg("-o")
            .arg(&probe_bin)
            .arg(&probe_src)
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        let ran = built
            && std::process::Command::new(&probe_bin)
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false);
        if !ran {
            eprintln!("no ASAN runtime; skipping the ASAN check");
            return;
        }

        // (label, elem_size, c_type, n, inputs, outputs, accesses, ref_body, widths)
        struct AsanCase {
            label: &'static str,
            elem_size: i64,
            c_type: &'static str,
            n: i64,
            inputs: Vec<&'static str>,
            outputs: Vec<&'static str>,
            accesses: Vec<m0::ir::Access>,
            ref_body: &'static str,
            widths: Vec<usize>,
        }
        let cases = vec![
            // zlib inffast.c:202-204 / :231-233 — the byte copies that are
            // 88.8% of the decompress workload's loop body.
            AsanCase {
                label: "zlib_inffast_byte_copy",
                elem_size: 1,
                c_type: "char",
                n: 258,
                inputs: vec!["from"],
                outputs: vec!["out"],
                accesses: vec![
                    m0_access_es(m0::ir::AccessKind::Write, "out", vec![1], 0, 1),
                    m0_access_es(m0::ir::AccessKind::Read, "from", vec![1], 0, 1),
                ],
                ref_body: "out[i] = from[i];",
                widths: vec![256, 512],
            },
            // klib khash L04 — the table-iterate axpy over khint32_t/int.
            // `vals` is read-modify-WRITTEN, so the emitter makes it the
            // writable output and `keys` the only const input.
            AsanCase {
                label: "khash_iterate_float_axpy",
                elem_size: 4,
                c_type: "float",
                n: 37,
                inputs: vec!["keys"],
                outputs: vec!["vals"],
                accesses: vec![
                    m0_access_es(m0::ir::AccessKind::Write, "vals", vec![1], 0, 4),
                    m0_access_es(m0::ir::AccessKind::Read, "keys", vec![1], 0, 4),
                    m0_access_es(m0::ir::AccessKind::Read, "vals", vec![1], 0, 4),
                ],
                ref_body: "vals[i] = keys[i] + vals[i];",
                widths: vec![256, 512],
            },
            AsanCase {
                label: "short_copy",
                elem_size: 2,
                c_type: "short",
                n: 21,
                inputs: vec!["from"],
                outputs: vec!["out"],
                accesses: vec![
                    m0_access_es(m0::ir::AccessKind::Write, "out", vec![1], 0, 2),
                    m0_access_es(m0::ir::AccessKind::Read, "from", vec![1], 0, 2),
                ],
                ref_body: "out[i] = from[i];",
                widths: vec![256],
            },
            // Controls: 8-byte elements were always correct, so these must
            // pass under ASAN too (they pin that the fix did not break the
            // historical path).
            AsanCase {
                label: "double_add_control",
                elem_size: 8,
                c_type: "double",
                n: 37,
                inputs: vec!["x", "y"],
                outputs: vec!["w"],
                accesses: vec![
                    m0_access(m0::ir::AccessKind::Write, "w", vec![1], 0),
                    m0_access(m0::ir::AccessKind::Read, "x", vec![1], 0),
                    m0_access(m0::ir::AccessKind::Read, "y", vec![1], 0),
                ],
                ref_body: "w[i] = x[i] + y[i];",
                widths: vec![256],
            },
            AsanCase {
                label: "double_offset_multi_control",
                elem_size: 8,
                c_type: "double",
                n: 37,
                inputs: vec!["a", "c"],
                outputs: vec!["b"],
                accesses: vec![
                    m0_access(m0::ir::AccessKind::Read, "a", vec![1], 1),
                    m0_access(m0::ir::AccessKind::Write, "b", vec![1], 2),
                    m0_access(m0::ir::AccessKind::Read, "c", vec![1], 1),
                ],
                ref_body: "b[i + 2] = a[i + 1] + c[i + 1];",
                widths: vec![256],
            },
        ];

        for case in &cases {
            // Exact footprints: an offset access needs its own headroom, so
            // each array is sized to the index range the scalar loop
            // actually touches (max index + 1).
            let slack = case.accesses.iter().map(|a| a.offset.as_const().unwrap_or(0)).max().unwrap_or(0).max(0);
            let loop_ = m0_loop(
                1,
                vec![m0::ir::IV::new("i", 0, case.n, 1)],
                case.accesses.clone(),
            );
            let ir = loop_ir_from_m0_with_kind(&loop_, LoopKind::Doall)
                .unwrap_or_else(|e| panic!("{} should lower: {}", case.label, e));
            let driver = generic_1d_driver(
                case.c_type,
                case.n,
                &case.inputs,
                &case.outputs,
                case.ref_body,
                slack,
            );
            for w in &case.widths {
                let simd = emit_simd(&ir, *w);
                assert!(
                    generic_simd_plan(&kernel_spec(&ir), *w).is_some(),
                    "{} @ {}: the ASAN cases must all be vectorized",
                    case.label,
                    w
                );
                if *w > host_max_simd_width() {
                    eprintln!(
                        "{} @ {}: emitted source verified; ASAN execution skipped (this \
                         host's widest executable vector is {} bits)",
                        case.label,
                        w,
                        host_max_simd_width()
                    );
                    continue;
                }
                let mut flags = width_flags(*w);
                flags.extend_from_slice(&NO_AUTOVEC);
                flags.push("-fsanitize=address");
                let (stdout, stderr, ok) = compile_run_generic(
                    &format!("asan_{}_{}", case.label, w),
                    &simd.source,
                    &driver,
                    &flags,
                );
                assert!(
                    ok && stdout.starts_with("OK"),
                    "{} @ {}: ASAN run failed (exited_ok={}, stdout {:?}):\n{}",
                    case.label,
                    w,
                    ok,
                    stdout.trim(),
                    stderr.trim()
                );
            }
        }
    }

    #[test]
    fn test_generic_multi_access_unit_stride_gets_simd_and_is_correct() {
        // BUG 3 (coverage): the unit-stride SIMD eligibility gate admits a
        // body with MORE THAN ONE access per iteration when EVERY access is
        // unit-stride affine on the innermost IV — the sound condition is
        // per-access, not per-body-count. This is zlib's inftrees offs shape
        // (read offs[i+1], write offs[i+2], read count[i+1] — 3 accesses per
        // iteration, all innermost coefficient 1); the write goes to a
        // write-only array here so the loop is Doall and the vectorization
        // is legal. Oracle: the same statement, scalar.
        match std::process::Command::new("cc").arg("--version").output() {
            Ok(o) if o.status.success() => {}
            _ => {
                eprintln!("no C compiler; skipping multi-access SIMD correctness check");
                return;
            }
        }
        let loop_ = m0_loop(
            1,
            vec![m0::ir::IV::new("i", 0, 37, 1)],
            vec![
                m0_access(m0::ir::AccessKind::Read, "a", vec![1], 1),
                m0_access(m0::ir::AccessKind::Write, "b", vec![1], 2),
                m0_access(m0::ir::AccessKind::Read, "c", vec![1], 1),
            ],
        );
        let ir = loop_ir_from_m0_with_kind(&loop_, LoopKind::Doall)
            .expect("3-access unit-stride body should lower");
        assert_eq!(ir.generic.as_ref().expect("generic payload").accesses.len(), 3);

        let hw = HardwareModel::detect_cached().clone();
        let cands = emit_candidates(&ir, &hw);
        for kind in [
            TransformKind::Simd,
            TransformKind::TiledSimd,
            TransformKind::SimdParallel,
            TransformKind::Full,
        ] {
            assert!(
                cands.iter().any(|c| c.kind == kind),
                "a multi-access unit-stride body must be offered {:?} (got {:?})",
                kind,
                cands.iter().map(|c| c.kind).collect::<Vec<_>>()
            );
        }

        let simd = emit_simd(&ir, 256);
        assert!(
            simd.source.contains("_mm256_loadu_pd(&a[i + 1])"),
            "the offset access must be vectorized as emitted:\n{}",
            simd.source
        );
        assert!(
            simd.source.contains("_mm256_storeu_pd(&b[i + 2]"),
            "the offset write must be vectorized as emitted:\n{}",
            simd.source
        );
        let driver = generic_1d_driver("double", 37, &["a", "c"], &["b"], "b[i + 2] = a[i + 1] + c[i + 1];", 2);
        let mut flags = width_flags(256);
        flags.extend_from_slice(&NO_AUTOVEC);
        let (stdout, stderr, ok) = compile_run_generic("multi_access_unit_stride_simd", &simd.source, &driver, &flags);
        assert!(
            ok && stdout.starts_with("OK"),
            "multi-access unit-stride SIMD must be bitwise-correct (exited_ok={}): {}{}",
            ok,
            stdout.trim(),
            stderr.trim()
        );
    }

    #[test]
    fn test_generic_multi_access_one_strided_gets_no_simd() {
        // The other half of the per-access condition: ONE strided access in
        // a multi-access body refuses SIMD at every width — a gather is
        // never guessed. The catalog offers no SIMD kind, and the emitter
        // degrades the SIMD-parallel form to the plain parallel body.
        let loop_ = m0_loop(
            1,
            vec![m0::ir::IV::new("i", 0, 64, 1)],
            vec![
                m0_access(m0::ir::AccessKind::Write, "b", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "a", vec![1], 0),
                m0_access(m0::ir::AccessKind::Read, "c", vec![2], 0),
            ],
        );
        let ir = loop_ir_from_m0_with_kind(&loop_, LoopKind::Doall)
            .expect("multi-access body with one strided access should lower");
        let hw = HardwareModel::detect_cached().clone();
        let cands = emit_candidates(&ir, &hw);
        for kind in [
            TransformKind::Simd,
            TransformKind::TiledSimd,
            TransformKind::SimdParallel,
            TransformKind::Full,
        ] {
            assert!(
                !cands.iter().any(|c| c.kind == kind),
                "a body with a strided access must not be offered {:?}",
                kind
            );
        }
        // Defence in depth: the emitter itself degrades (the catalog and the
        // emitter agree by construction).
        let params = TransformParams {
            tile_sizes: vec![],
            simd_width: 256,
            thread_count: 4,
            tile_level: 0,
            use_openmp: true,
            use_intrinsics: true,
            prefetch_distance: None,
            omp_schedule: None,
        };
        let sp = emit_kernel(&ir, &params, TransformKind::SimdParallel);
        assert!(
            !sp.source.contains("_mm"),
            "a strided access must degrade to the plain parallel form:\n{}",
            sp.source
        );
        assert!(sp.source.contains("#pragma omp parallel for num_threads(4)"));
    }
}
