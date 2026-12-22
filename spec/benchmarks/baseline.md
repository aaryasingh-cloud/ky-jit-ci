# Baseline Data — 2026-11-07 (pre-Phase-0)

Source: `reports.md` (2026-11-06), `remaining.md`. V8 reference: node v22.23.3 (V8 12.4).

## 1. Kernel checksums (must remain invariant — AGENTS.md §4.3)

| Kernel | Checksum | Source |
|--------|----------|--------|
| fib | 832040 | `bench/jx/fib.js` |
| mandelbrot | 97350000 | `bench/jx/mandelbrot.js` |
| spectral | 0 | `bench/jx/spectral.js` |
| fannkuch | -29539 | `bench/jx/fannkuch.js` |
| nbody | -5902 | `bench/jx/nbody.js` |

Verify: `./run_kernels.sh <path-to-jx-binary>`

## 2. Correctness baseline

| Suite | Count | Status |
|-------|-------|--------|
| Lib tests | 734 | all pass |
| Integration tests | 1200+ | all pass |
| Strings | 177 | pass |
| Collections (Map/Set) | 177 | pass |
| Dynamic (eval/Function/with) | 101/106 match node | pass (5 known gaps) |
| Crashes (SIGSEGV/SIGABRT regression) | 0 signals | pass |

## 3. Performance baseline (current single-tier JIT)

| Metric | Value | Notes |
|--------|-------|-------|
| SPP vectorization speedup | 1.72x–34x execution-only | element-wise maps; parameter-scalar broadcast 5–34x, 2.5–2.8x faster than node |
| GC nursery (minor) | ~4.3µs | copying nursery, bump + Cheney |
| GC incremental max pause | <1ms (measured ~160µs) | allocation-driven slices |
| PEO regalloc spills | 0 on fib/mandelbrot; inherent where χ(G) > 12 (nbody/spectral/fannkuch) | optimal coloring |
| SPP on/off | byte-identical on all 5 kernels | `JX_SPP_OFF=1` |

## 4. Known gaps carried into Phase 0+

- fannkuch BCE discharge blocked (soundness: nested grow-path loops) — Phase 4 facts
- Proxy/Reflect parse-only — Phase 2
- direct-eval scope capture partial — Phase 2
- WeakMap/WeakSet not started (ephemeron GC) — Phase 2+
- GC background marker designed, not wired (needs backend safepoints) — Phase 3
