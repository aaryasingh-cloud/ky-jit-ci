# Agent 2: Packed ES2023 Array bulk-copy optimization — Round 2

**Date:** 2026-12-09 UTC
**Code commit:** `ce5ab170f546bd3a4504f920d1f871e3c335f1fe`
**Modified implementation:** `src/vm/ops_arrays.rs` only (+56 lines)
**Checkout:** Existing `main`; no branches or worktrees were created.

## Semantic contract and fallback

For `Array.prototype.toReversed`, `Array.prototype.with`, and
`Array.prototype.toSpliced`, the existing VM caller proves a dense,
hole-free Array receiver and primitive index arguments. The Array helper
completes all `length` and argument conversions and then checks the
`dense_array_covers_indices` predicate: ordinary Array shape, matching
backing-store length, no holes, no indexed descriptors, no named sidecar.

Only after those checks can it bulk-copy the original own data elements
without executing a property lookup for every source index. Each method
returns a fresh ordinary Array (ES2023 copying methods ignore @@species).
`with` replaces one copied value; `toSpliced` copies head/tail and
inserts arguments; `toReversed` clones elements in reverse order.

Holey, sparse, accessors, inherited getter, Proxy, Array-subclass and
effectful coercion cases stay on their previously implemented generic
or resumable continuations. No Value/GC layout or write barrier changed.

## Correctness evidence

| Gate | Result |
| --- | --- |
| Rust VM Array unit tests | 9/9 passed; includes new copying-method test |
| Adaptive-controller unit tests (unchanged implementation) | 7/7 passed |
| Heap compaction/remap/sidecar tests | 3/3 passed |
| Node differential: copying-hot, copying semantics, GC, exotic/proxy, small arrays | Matched |
| Test262 toReversed/toSpliced/with | 132/136 passes before and after; zero new failing scenarios |
| Previous Agent 2 Test262 push/pop/slice/fill/copyWithin cohort | 334/358 passes before and after; zero regressions |
| Total targeted scenario comparison | 466/494 passing, zero newly failing |
| Moving-GC JavaScript stress | 4 collections, 4 compactions; checksum matches Node |
| Richards (strict VM) | JS2_richards_PASS |

Four existing `toSpliced` failures cover enormous array-like lengths
near 2^53-1; they remain outside the new guarded fast path. These two
targeted Test262 cohorts are not a complete strict Test262 release audit.

## VM-only release performance

AMD EPYC-Rome; pinned to logical CPU 4; `JX_FORCE_VM=1`;
`perf stat -x` across three repetitions for array workloads.

Archived before binary:
`409fe1e16f52328fe405ef15467332ff7863345ceaafa47a9866d0b6a94469cf`

Frozen candidate:
`c948d77fb38468e94a56ed5983189761588a8c9b48f4763034662b2209a3730c`

| Workload and metric | Before | After | Reduction |
| --- | ---: | ---: | ---: |
| Large packed copies, instructions | 1,574,873,297 | 266,867,137 | 83.05% |
| Large packed copies, cache misses | 2,281,409 | 1,906,161 | 16.45% |
| Large packed copies, cycles | 558,506,885 | 226,852,012 | 59.38% |
| Small packed copies, instructions | 2,069,555,748 | 1,689,274,150 | 18.38% |
| Small packed copies, cache misses | 2,958,875 | 2,871,461 | 2.95% |
| Small packed copies, cycles | 870,771,941 | 776,180,545 | 10.86% |

Large-copy fixture checksum: `779450`, identical on Node and both
JX binaries. Measured elapsed time: **0.17s -> 0.07s**.
Peak RSS: **94,208 KiB -> 94,592 KiB** (384 KiB higher).
Small-copy fixture checksum: `449970`, identical on Node and both
JX binaries. Richards retired instructions: 7,265,171,592 (prior
release) versus 7,265,527,512 (candidate), effectively unchanged.

On the same large-copy input, Node/V8 retired 135,821,882 instructions
and Node/V8 JITless retired 153,984,536; current JX retired
266,867,137 (about 1.73x JITless instructions).

**Attribution caution:** Concurrent agents changed other VM source files
between frozen release binaries; these are whole-binary A/B measurements,
not an isolated attribution of every delta to this single source patch.

## Task A / remaining work

The existing `AdaptiveController` and predecoded instruction/IC machinery
were inspected and unit-tested, but the controller's `record_execution`
has no observed production call sites in the audited source. Do not add a
parallel quickening pipeline: connect hot function/backedge/site feedback
to Agent 1's owned interpreter and decoded epoch, with module-generation
invalidation and the existing guarded fallback. No such shared-file edits
were made by Agent 2 in this round.

Full elements-kind transitions, sparse dictionary storage, strict full
Test262 sign-off, complete DeltaBlue and JetStream, and native tier
performance are not claimed by this patch.

**Reproduction logs and frozen binaries:**
`/mnt/kyvelix-builds/agent2-adaptive-arrays-r2-20261209/`.
