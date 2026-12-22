# JX SPP/UDDP Native Affine Loop — Evidence & Acceptance Audit

**Date:** 2026-12-09. **Branch:** main. **Scope:** only the verified active tree and binary identified below.

## Exact executable identities

- JX candidate (debug): `3e241d2137588f7b7595c2d88bf5999b7e708a3ce7d8980f216e4c08b99eebad` (SHA-256).
- Independent external `m0-check`: `9ebfda049dc8a566a857797c53cfd7c0b8789c4e317637e011ad6ffefa5f3dcf` (SHA-256).
- The differential and candidate timing harnesses copy executable snapshots to a private SSD directory, rechecking content hashes before/after each suite.
- The P13 standalone test was compiled from the checked-in Rust integration test with `rustc --test` because shared Cargo build targets were locked by other agents. The native binary was built after the eight integrated source files; the recorded SHA matched the differential/benchmark SHA.

## Completed validation

- **P13/P15 suite:** 14 passed, 0 failed; see `reports/spp_p13_cert_20261209.log`.
- **Frozen Test262 manifests:** 128 + 654 + 120 = 902 scenarios; 0 regressions, 3 improvements.
- **P13 native differential:** 15 full-buffer checksum fixtures pass native OFF/ON; actual execution of scalar, specialized LLVM AVX2, and supported two-worker `Parallel2` verified by strategy markers.
- **P13 opt-in invariance:** 24 eligible and refused scenarios matched; checker missing/invalid and unsupported shapes decline before native effects.
- **P15 proof-cache behavior:** one independent checker subprocess per identical parametric theorem across repeated calls, different trip counts, and different buffers; domain/extent boundaries, missing leases, shape substitution and changed checker identity are independently gated.
- **Separate Node vs JX strict-VM vs native differential:** 14/14 including loop-carried RAW/WAR dependence, bounds refusal, zero trip, callback effects, exception ordering, ordinary array, ambiguous function ID, and missing checker.

## Candidate whole-process timings — not release results

Measured by `scripts/spp_native_break_even.py` on the frozen **debug** binary under concurrent compilation/tests. Both columns are the same default JX invocation; one has SPP native opt-in OFF (baseline), the other ON (proof-gated). Includes JX startup, source compilation, the external M0 subprocess when needed, loop work, and checksum. Samples per mode: 2. This is NOT isolated LLVM compilation latency, NOT release-performance evidence, and NOT an identified break-even threshold.

| Int32Array loop iterations | Guest calls | Opt-in OFF median (s) | Native ON median (s) | Native / OFF |
|---:|---:|---:|---:|---:|
| 64 | 1 | 2.024 | 1.964 | 0.970x |
| 64 | 8 | 1.953 | 2.013 | 1.031x |
| 4096 | 1 | 1.984 | 2.030 | 1.023x |
| 4096 | 8 | 2.090 | 2.160 | 1.034x |
| 32768 | 1 | 2.241 | 2.234 | 0.997x |
| 32768 | 8 | 2.566 | 2.296 | 0.895x |

## Mission acceptance matrix (conservative)

| Acceptance condition | Evidence-based verdict |
|---|---|
| Real JS loops automatically enter PC-SSA discovery | **NOT COMPLETE**: production opt-in uses structural AST recognizer `src/vm/spp_affine_native.rs::recognize`; limited canonical loop shapes, not generic PC-SSA CFG loop enumeration. |
| Independent SPP/UDDP controls admission | **VERIFIED FOR SUPPORTED SHAPES**: symbolic affine proof, external M0 checker, independent byte verifier and fresh backing proof/lease; checker refusal declines. |
| General scalar-native execution | **PARTIAL**: proof-gated scalar Rust loop executor handles bounded affine Int32Array patterns, but not arbitrary proved PC-SSA loops lowered to LLVM. |
| SIMD and multicore for proven-safe supported loops | **VERIFIED ON P13 FIXTURES**: specialized LLVM AVX2 interleaved layout, and two-worker DOALL with distinct iteration footprints. Other layouts are scalar or refused. |
| Unsupported/unsafe loops use strict JX VM (no reference interpreter) | **VERIFIED ON TESTED SHAPES**: opt-in declines without native entry; forced strict VM/Node outputs agree. No blanket guarantee for untested JS semantics. |
| Targeted Test262 no new failures | **VERIFIED FOR FROZEN 902**: 0 regressions, 3 improvements. Entire current Test262 suite not rerun here. |
| GC, bounds, alias, exception, proof tampering | **PARTIAL**: real-source bounds/overlap/exception/fail-closed and P15 lease/shape/checker tests pass. A comprehensive independently forced *moving-GC-during-boundary* campaign was not performed. |
| Adaptive profitability, compiled kernel cache, break-even | **NOT COMPLETE**: symbolic proof cache verified. No production general-kernel cache, measured per-kernel compile-time break-even, or profile-driven optimal tier selection evidenced by this audit. |
| End-to-end matched **release** benchmarks | **NOT COMPLETE**: only debug whole-process candidate comparisons, with startup and concurrent workload confounding. |
| Verified work committed on main | **DONE FOR TESTS AND THIS REPORT**: independent tests/harness/bench/report are committed. Other agents' dirty source changes are intentionally NOT staged, reset or claimed integrated. |

## Reproduction

```bash
cd /root/extraction/dataset/data/ky-jit/ir
python3 scripts/spp_node_differential.py \
  --jx /mnt/kyvelix-builds/target-p15/debug/jx \
  --checker /mnt/sharedata/worktrack/jx-gpt6-independent-20261204/target/release/m0-check \
  --scratch /mnt/kyvelix-builds \
  --report reports/spp_node_differential_20261209.json
python3 scripts/spp_native_break_even.py \
  --jx /mnt/kyvelix-builds/target-p15/debug/jx \
  --checker /mnt/sharedata/worktrack/jx-gpt6-independent-20261204/target/release/m0-check \
  --scratch /mnt/kyvelix-builds --samples 2 \
  --report reports/spp_candidate_break_even_20261209.json
```

**Unmet conditions are blockers, not claimed completed features.** The currently dirty VM/LLVM/SPP source files belong to concurrent agents, so this audit deliberately did not commit or overwrite them.
