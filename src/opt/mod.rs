// Optimization passes over the SSA IR (Readme Part 6.1, 6.2).
pub mod bce;
pub mod escape;
// RETIRED 2026-12-05: `licm` — zero production callers (loop-invariant motion
// lives in the T1/T5 pipeline passes); removed per the freeze rule.

// Phase E (WORK_BREAKDOWN.md): proof-gated T1–T5 transforms over PC-SSA.
// Each transform declares its required facts and is validated by the
// IndependentVerifier (src/ir/pcssa/transform.rs) — never self-validated.
pub mod fact_producers;
pub mod t1_numeric;
// Phase E1 pass driver: walks an admitted PC-SSA function, produces facts,
// witness-checks + verifier-validates each candidate T1 rewrite, and reports
// every op it could NOT prove (those fall back to a runtime helper call).
pub mod t1_pass;
// BASELINE Phase 7.1 (FINAL.md §7 T1): typed-memory elimination — a focused
// pass that rewrites a typed-array element load/store into a raw unboxed
// access at a computed byte offset, gated on the full witness set
// (NonNull + ExactType + ExactInteger + IntRange + InBounds vs the
// ESTABLISHED length + StableBacking + GcPin + NoByteOffsetOverflow) and
// validated by the IndependentVerifier. Producer side only; the independent
// replay lives in `tests/verify/t1_mem.rs`.
pub mod t1_mem;
// BASELINE Phase 7.3 (FINAL.md §7 T3): call-target specialization,
// devirtualization, bounded inlining, constant-argument specialization and
// intrinsic lowering. Producer side only — `verify::t3_calls` disposes.
pub mod t3_calls;
pub mod t3_pass;
// BASELINE Phase 7.2 (FINAL.md §7 T2): property load/store specialization —
// direct-offset rewrite behind the full C2 guard set when the static proof
// holds, guarded recipe when it does not, generic otherwise. Producer side
// only; the independent replay lives in `tests/verify/t2.rs`.
pub mod t2_property;
// BASELINE Phase 7.5 (FINAL.md §7 T5): loop interchange / fusion / tiling
// eligibility. Every transform is licensed by a replayable dependence
// witness (affine access relations + RAW/WAR/WAW + loop-carried values) that
// the independent replay in `tests/verify/t5.rs` re-derives from the raw IR.
// Producer side only — no transform is emitted without the witness.
pub mod t5_loop;
// BASELINE Phase 7.4 (FINAL.md §7 T4): escape analysis + scalar replacement
// with materialization at every observable edge. Producer side only; the
// independent replay lives in `tests/verify/t4.rs`.
pub mod t4_escape;
// BASELINE Phase 7 (FINAL.md §7): the single opt-pipeline runner. Chains
// T1 → T2 → T3 → T4 → T5 over semantic PC-SSA, threading the function image
// and the effect map, enforcing the global budgets, and re-verifying every
// pass's report with that family's *independent* checker before the next
// pass runs (finding F3). A refusal rolls that pass back to the pre-pass
// image and keeps the generic path; it never cascades. The independent
// replay lives in `tests/verify/pipeline.rs`.
pub mod pipeline;

// Phase 11 (BASELINE.md): Advanced Optimization Research — measured need required.
pub mod simd_tiling;
pub mod tripcount;
// BASELINE Phase 4 (FINAL.md §7, finding F3): relational range analysis — a
// witness-carrying `RelationalBound` fact producer over Braun SSA. Tracks the
// multiplicative/inverse relations (x*(k/x), x^2*(1/x^2), and the nbody
// square-dominance `dx*mag`) that interval analysis alone cannot see, and
// fails closed on anything unproven. Producer side only; the independent
// replay lives in `tests/verify/relational.rs`.
pub mod relational;

// P1/P3 opt-in affine extraction + proof model; not a native-admission gate.
pub mod spp_affine_extract;
pub mod spp_affine_math;
// P2 conservative UDDP agreement audit, opt-in and fail-closed.
pub mod spp_m0_audit;

// Runtime-binding gate for math certificates and borrowed backing stores.
pub mod spp_runtime_gate;

// Opt-in extra proof restriction before the existing independent SPP gate.
pub mod spp_affine_preflight;
pub mod spp_proof_packet;
