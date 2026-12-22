# Agent 2 — Round 4 packed Array search (2026-12-10)

Merged directly on main: 75a6fac8e665fd413e42a0574d072c8e2d4b015b

## Implementation

Array.indexOf, Array.lastIndexOf and Array.includes now scan a proven packed
own-data backing vector directly after observable length and fromIndex
coercions. Fail-closed guard rejects holes, descriptors, accessors, exotic
objects and Proxies. Strict equality, SameValueZero, BigInt equality and
the 16,777,216-index search budget are preserved. Any unproven receiver
continues through the previous rooted VM search continuation.
No source changes to shared adaptive controller, bytecode, GC or native tier.

## Correctness

Array Rust unit tests: 11/11 passed.
Node-matched: packed 3000-element benchmark; 165-case deterministic search
matrix with BigInt, NaN, signed zero, omitted/explicit fromIndex; object-GC
fixture with its moving-GC summary captured in gc-after.stats.
The edge-case fixture matched the frozen R3 output exactly, including the
pre-existing Proxy deviation from Node. Baseline Test262 search failures:
Array.prototype.includes/get-prop.js (default and strict scenarios).

| Targeted Test262 cohort | Before | After |
| --- | ---: | ---: |
| Search indexOf/lastIndexOf/includes | 854/856 | 854/856 |
| Reverse and copyWithin | 100/114 | 100/114 |
| ES2023 copying methods | 132/136 | 132/136 |
| push/pop/slice/fill/copyWithin | 334/358 | 334/358 |

Every scenario was compared by file and scenario; zero newly failing
scenarios. These cohorts include some overlapping cases and are not
a full Test262 release sign-off.

## VM-only performance

AMD EPYC-Rome, JX_FORCE_VM=1, CPU core 4, three perf repetitions.
Other agents had active builds so cycle/memory effects may be affected
by contention; retired instructions are more robust.
R3 release SHA256: c5eefb00140fa7b4735d442fe1ac5d4cbb8b828c690f799c3698583a70bea364
R4 release SHA256: fdff947b58b565b53ee67dc791b7a589aa5be41a68ce9417f3e7b8696fb22a9d

| Counter | Before | After | Reduction |
| --- | ---: | ---: | ---: |
| instructions | 6,689,586,078 | 1,464,331,530 | +78.11% |
| cache-misses | 3,099,142 | 1,409,558 | +54.52% |
| cycles | 2,018,678,508 | 559,222,086 | +72.30% |
| small-array instructions | 2,552,028,423 | 2,056,465,760 | +19.42% |
| early-hit instructions | 166,261,430 | 162,434,902 | +2.30% |

V8 JITless retired 237,469,760 instructions on the same fixture.
Other agents had modified other shared VM files between release builds;
whole-binary deltas cannot be attributed exclusively to the patch.
Live AdaptiveController recording was still absent outside tests at
the source audit. Other agents own the uncommitted shared VM changes.

Raw logs: /mnt/kyvelix-builds/agent2-adaptive-arrays-r4-20261210
