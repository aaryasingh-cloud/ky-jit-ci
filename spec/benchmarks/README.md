# Benchmark Harness — Contract

- **Status**: Phase 0 deliverable (FINAL.md §17, §18 P0; AGENTS.md §0.1)
- **Baseline data**: [baseline.md](baseline.md)
- **Runner**: [run_kernels.sh](run_kernels.sh)

## 1. Measurement boundaries (FINAL.md §17.1) — measure separately

1. generic bytecode execution (JX-VM)
2. Metal native execution (JX-Metal)
3. complete engine execution (parse + link + compile)
4. cold start vs warm artifact-cache start
5. object/property/call workloads
6. allocation and GC workloads
7. strings, RegExp, JSON, Map/Set, built-ins
8. numeric typed-array and affine-loop workloads
9. parallel SPP tasks incl. launch/join cost
10. tail latency under compilation, GC and invalidation

## 2. Differential oracle

- node v22.23.3 (V8 12.4) as reference (reports.md header).
- Compare native kernels against equivalent C/C++ on the same CPU with **identical
  strict/relaxed FP semantics** — never strict JX vs fast-math C (FINAL.md §17.1).
- Report individual workloads, distributions, confidence intervals; geometric mean is a
  summary, not evidence. Publish rejected optimizations and unsupported cases (FINAL.md §17.1).

## 3. Memory accounting (FINAL.md §17.2) — separate

runtime binary RSS; per-context baseline; bytecode/source metadata; live JS heap; GC
metadata + remembered sets; native code + relocations; PC-SSA/proof metadata; peak
compiler memory; debug data; optional Intl/RegExp data. Report RSS + peak, not just heap.

## 4. Required ablations (FINAL.md §17.3)

AST reference vs bytecode generic; no-IC vs mono/PIC/megamorphic; whole-function vs
bounded block/loop versioning; static facts vs guarded assumptions; LLVM vs Cranelift
from identical verified input; escape vs partial-escape/SROA; scalar vs unrolled/SLP/
vector/tiled/parallel SPP; with/without native continuation points; AOT-only vs adaptive
(cold/warm/total time, p99/p999); JXGC vs MMTk only after equivalent integration.

## 5. Invariants checked by every run (AGENTS.md §4.3)

- 5 kernel checksums unchanged (see baseline.md)
- no SIGSEGV/SIGABRT; deterministic; no compiler panics; no stray `eprintln` in `src/`
- `JX_SPP_OFF=1` byte-identical behavior to SPP-on for all 5 kernels
