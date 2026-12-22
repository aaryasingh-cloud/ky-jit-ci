# Agent 2 — Round 3: Guarded packed Array mutations

**Integrated directly on main:** `31888c0eef5aa3d820e84939513ae39f17c15426` (only `src/vm/ops_arrays.rs`).

## Implementation

Guarded direct backing-vector fast paths for `Array.prototype.reverse` and
`copyWithin`. The guard requires ordinary packed own data slots, unmodified
array length, no indexed descriptors/accessors, ordinary shape, and an
extensible receiver with writable length. All number conversions finish
before mutation. `copyWithin` clones in ECMAScript overlap direction;
`reverse` uses the backing vector reversal. Failure falls through to the
original per-index `HasProperty`, `Get`, `Set` and `Delete` logic.
No interpreter, native tier, Value representation, or GC layout changed.

## Correctness

- Rust Array unit tests: **10/10 passed** (includes overlap/identity test).
- Existing adaptive controller tests: **7/7 passed**; moving-GC relocation: **3/3**.
- Node differential fixtures: dense mutation, holes/prototypes/readonly
  descriptors, overlapping ranges, and moving-GC object graphs all match.
- Moving-GC JS fixture ran **6 collections and 6 compactions**.
- Array.reverse/copyWithin Test262 cohort: **100/114** before, **100/114** after.
- ES2023 copying methods: **132/136** before, **132/136** after.
- Previous push/pop/slice/fill/copyWithin cohort: **334/358** before, **334/358** after.
- Combined **608 scenario executions**, including overlapping cohorts: **566 -> 566** passes, **zero newly failing scenarios**.
- Richards remains **JS2_richards_PASS**.

## Release VM-only performance

AMD EPYC-Rome, `JX_FORCE_VM=1`, pinned CPU 4; three perf-stat repetitions
for Array workloads; same JS inputs and release settings.
Before binary SHA256: `c948d77fb38468e94a56ed5983189761588a8c9b48f4763034662b2209a3730c`.
After binary SHA256: `c5eefb00140fa7b4735d442fe1ac5d4cbb8b828c690f799c3698583a70bea364`.

| Workload / counter | Before | After | Reduction |
| --- | ---: | ---: | ---: |
| Dense reverse/copyWithin instructions | 2,964,358,847 | 1,622,030,259 | +45.28% |
| Dense reverse/copyWithin cache misses | 2,765,548 | 1,801,547 | +34.86% |
| Dense reverse/copyWithin CPU cycles | 1,091,049,218 | 677,558,685 | +37.90% |
| Small-array mutation instructions | 2,374,564,612 | 1,403,513,234 | +40.89% |
| Small-array mutation cycles | 936,612,097 | 598,126,047 | +36.14% |
| Richards retired instructions | 7,265,527,512 | 7,170,392,345 | +1.31% |

Baseline V8 JITless retired 273,763,961 instructions on the dense mutation
fixture. All checksum outputs matched Node.

**Attribution caveat:** multiple other agents edited shared VM code between
these frozen release builds; whole-binary deltas cannot be exclusively
attributed to this single Array patch. Test262 cohorts are targeted, not
a full strict VM-only release sign-off.

## Remaining limitations

Live AdaptiveController recording, guard/invalidation feedback in the decoded
epoch, complete elements-kind transitions and a full Test262 sign-off remain
separate work. Agent 1 owns shared interpreter/dispatch edits.

Raw evidence: `/mnt/kyvelix-builds/agent2-adaptive-arrays-r3-20261209`.
