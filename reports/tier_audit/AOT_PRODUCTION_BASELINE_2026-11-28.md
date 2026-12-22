# AOT production baseline — 2026-11-28

Controlling documents: dataset/BASELINE.md, AGENTS.md, bench/README.md, spec/benchmarks/baseline.md. No architecture changes. Concurrent source changes preserved.

Frozen baseline SHA256: `f39d820e8f23bca3d65dd344c65f39dcf77c06a8919337f76221b1876df96bb7`. Later agent-built release SHA256: `a0285e7c70e0a30c37a5120ed643522978b0566dee3d22f296bc515f61832a59`. Node v22.23.5; LLVM 21.1.8. Seven fresh process samples for successful workloads; timeout 2 s baseline, 3 s later library run. Concurrent VPS load makes these screening data, not formal admission confidence intervals.

## Kernels (baseline, actual legacy native, not LLVM Metal)

| Kernel | Node ms | JX ms | JX/Node | JX peak RSS KiB |
|---|---:|---:|---:|---:|
| fib.js | 46.154 | 31.012 | 0.672 | 60928 |
| mandelbrot.js | 339.671 | 325.872 | 0.959 | 61312 |
| nbody.js | 45.007 | 46.767 | 1.039 | 65920 |
| spectral.js | 44.05 | 33.744 | 0.766 | 62720 |
| fannkuch.js | 47.726 | 53.506 | 1.121 | 68320 |

## Real library sample — later build

| Library | Strict LLVM | Hybrid | Reference-only JX/Node |
|---|---|---|---:|
| deepmerge-package.js | declined_or_compile_error | execution_error | 0.563 |
| dayjs-package.js | declined_or_compile_error | execution_error | 0.987 |
| astring-package.js | declined_or_compile_error | execution_error | 0.888 |
| lodash.js | declined_or_compile_error | declined_or_compile_error | 3.146 |
| big-abs.js | declined_or_compile_error | execution_error | 2.468 |

## Root causes and next engineering gates

- Strict LLVM rejects every tested library and all five kernels. The scalar bridge admits closed, one-function, one-block numeric SSA; standalone LLVM artifact output is not wired. Do not mislabel legacy x86-64 or reference execution as LLVM AOT.
- Deepmerge: dynamic Array.isArray / Symbol.for. Day.js: mixed string and integer representation / VM call dispatch. Astring: exception exits / String.prototype.repeat. Lodash: dynamic ToString / captured closures. Big.js: environment-cell lowering / VM runtime. Full diagnostics are in the JSON ledger.
- Native admission and shared runtime semantics first; verified function-entry ABI, control-flow/phi, calls and effectful helpers, then per-function artifact deployment. Keep interpreter outside production execution. No unverified replay after guest entry.
- Compilation currently constructs target machines across builder, pipeline and emitter. Measure cost before consolidating; other agents are editing these files. Do not enable persistent native reuse before identity, ABI and package compatibility are verified.
- New harness bench/tools/aot_production_matrix.py freezes binary, hashes source, checks exact stdout plus actual tier entry and completion, rejects failed assertions, records wall time/RSS, and terminates timeout process groups. Nine verdict/timeout controls passed.
- This round changed benchmark tooling only; no claimed compiler speedup or production-ready release. No Test262, full library corpus or cross-architecture gate run.

Raw evidence: /mnt/temp/jx-aot-production-20261128/baseline-matrix-7run.json and candidate-library-matrix.json.
