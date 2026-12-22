# Agent 2 — JX adaptive-hot-bytecode audit and Fast Arrays optimization

**Date:** 2026-12-09 (UTC)
**Target:** existing `main` checkout, no worktrees or source copies
**Implementation commit:** `75094f9137f59a644874b7875c908a03de2809f3`
**Source changed:** `src/vm/ops_arrays.rs` only (73 insertions, 27 deletions)

## Scope and integration safety

- Read `AGENTS.md`, `spec/benchmarks/baseline.md`, strict Test262
  baselines, VM predecoded dispatch/IC code, and the existing Array helpers.
  The requested root `BASELINE.md` was absent.
- `src/vm/adaptive.rs`, `src/vm/bytecode.rs`, the interpreter, shared
  Value/GC layout, and native tiers remained untouched by Agent 2 because
  concurrent agents owned or edited those surfaces.
- The existing `AdaptiveController::record_execution` has unit-test callers
  but no live execution call site at the time of the source audit.
  No duplicate hotness/quickening pipeline was introduced.

## Changes implemented

- Guarded ordinary dense indexed reads avoid a redundant heap lookup and
  defer TypedArray shape classification to non-array receivers.
- Descriptor-aware one-item push no longer allocates a transient `Vec`.
- Dense multi-element push reserves once, extends once, verifies maximum
  length, and preserves the proper Int/Float length representation.
- Dense `Array.prototype.slice` copies only the selected range, rather than
  cloning its entire backing `Vec<Value>` before taking a second copy.
- Existing holey, sparse, prototype, descriptor, getter, proxy and TypedArray
  fallback paths were retained. No heap layout or write barrier changed.

## Correctness results

| Gate | Result |
| --- | --- |
| Focused Rust `vm::ops_arrays` unit tests | 8/8 passed, includes 2 new tests |
| Existing moving-GC remapping/sidecar tests | 3/3 passed |
| Existing adaptive-controller unit tests | 7/7 passed |
| Node differential fixtures, frozen release | 8/8 matched (7 main + TypedArray) |
| Targeted official Test262 Array cohort | 334/358 before, 334/358 after; **zero per-scenario regressions** |
| Release GC stress | 4 collections and 4 compactions; output checksum matches Node |
| JetStream-style Richards | `JS2_richards_PASS` before and after |

Targeted Test262 cohort: Array `push`, `pop`, `slice`, `fill` and
`copyWithin` with both default and strict scenarios; 358 scenarios total,
24 known prior failures. This is **not** a full Test262 sign-off.

## VM-only release performance

Host AMD EPYC-Rome; `JX_FORCE_VM=1`, `taskset -c 4`, the same JS input
and Cargo release profile. `perf stat -x` hardware counters, three repeats
for array/IC/utilities workloads, one Richards run.

**Archived prepatch binary SHA-256:**
`9f839eabd37d2a1f4318eeab927ee7745df4800526f51837186c6d0b269b084c`

**Frozen candidate release binary SHA-256:**
`409fe1e16f52328fe405ef15467332ff7863345ceaafa47a9866d0b6a94469cf`

| Workload | Instructions before → after | Cache misses before → after | Cycles before → after |
| --- | ---: | ---: | ---: |
| Small slices of large arrays | 1,284,583,184 → 310,041,239 | 7,494,066 → 1,528,986 | 1,008,213,168 → 171,053,513 |
| Dense push/read/slice/pop | 2,997,508,437 → 2,998,281,296 | 4,722,473 → 5,258,169 | 1,228,168,247 → 1,209,434,355 |
| Hot polymorphic property reads | 1,107,906,472 → 1,107,561,941 | 1,017,462 → 970,997 | 448,059,325 → 446,687,234 |
| Map/filter/reduce utilities | 869,229,599 → 869,246,456 | 2,177,762 → 2,298,858 | 375,389,850 → 390,693,114 |
| Richards | 7,268,757,782 → 7,265,171,592 | 19,397,945 → 12,609,497 | 3,361,045,063 → 3,107,563,204 |

- Large-array slicing: **75.86% fewer instructions** and **79.60% fewer
  cache misses**. Elapsed time **0.39 s → 0.05 s** on the matched fixture;
  RSS **65,596 → 65,852 KiB**.
- Mixed dense-array operations: instructions effectively flat
  (approximately 0.03% more); elapsed **0.36 s → 0.39 s**;
  RSS **69,760 → 70,784 KiB**. Do not claim a general speedup.
- Richards instructions effectively flat; the prior Node/V8 comparator
  retired 288,062,284 instructions versus 7.265B for current JX VM.
- **Attribution limitation:** concurrent agents changed unrelated VM files
  between frozen binary snapshots. Counter differences are observed
  whole-build deltas, **not** isolated proof of the contribution from
  `ops_arrays.rs` alone.

## Remaining work

- Connect existing feedback/hotness to the `decoded_epoch` dispatch and
  bytecode sites in coordination with Agent 1. Runtime quickening, numeric
  superinstructions, shared native-tier feedback and invalidation are not
  complete in this pass.
- Full packed/holey/dictionary elements-kind storage and transitions require
  shared Heap/Value/GC changes; not implemented here.
- DeltaBlue, full JetStream, startup and native-tier benchmarks, and a
  full strict VM-only Test262 sign-off remain outstanding.

**Reproduction artifacts:** `/mnt/kyvelix-builds/agent2-adaptive-array-20261209/`
contains frozen binaries, JS fixtures, per-scenario JSON, Rust gate logs,
GC diagnostics and matched performance-counter outputs.
