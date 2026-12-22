# Agent 2 — Round 6 packed primitive Array.join

Merged directly on main: 82ed9f07e7f1d459189fcd0e7e3933d7c6aef88c

From the live Array.join builtin dispatch, after proving an ordinary
packed Array of primitive own values and a pure separator, JX joins directly to a UTF-16 buffer.
Holes, descriptors/accessors, objects with guest conversion and exotic
receivers keep the existing resumable property-aware VM implementation.
The previous direct path allowed output beyond the resumable path 8Mi cap; this support remains.
R6 and R6B candidates were rejected: R6 bypassed the live dispatch, and R6B failed the retired-instruction admission gate. R6C also uses allocation-free Int32 UTF-16 emission.

## Correctness
Rust Array unit suite, Node differential fixtures, moving-GC stress,
targeted official Test262 and Richards VM-only checks passed.

| Test262 cohort | Before | After |
| --- | ---: | ---: |
| join | 48/48 | 48/48 |
| tostring | 20/22 | 20/22 |
| search | 854/856 | 854/856 |
| mutate | 100/114 | 100/114 |
| copying | 132/136 | 132/136 |
| original | 334/358 | 334/358 |

Scenario keys were compared individually; zero newly failing.
Some cohorts overlap; this is not full Test262 sign-off.

## Frozen VM-only performance

Before SHA256: 45b6852fc5242dde5d5ffaba57bb2f3e41832b334719067210279301b1bf00c9
After SHA256: 012d1efd49b61ce1f05d9c2cef1d419b86f5dfae08fb3e9f978d85612ad7ca1c
AMD EPYC core 4, JX_FORCE_VM=1, three perf-stat repetitions.

| Workload | Metric | Before | After | Reduction |
| --- | --- | ---: | ---: | ---: |
| long | instructions | 1,622,876,996 | 1,485,383,493 | +8.47% |
| long | cache-misses | 2,767,292 | 2,192,910 | +20.76% |
| long | cycles | 722,272,498 | 628,705,489 | +12.95% |
| small | instructions | 632,539,307 | 642,899,786 | -1.64% |
| small | cache-misses | 1,725,841 | 1,298,709 | +24.75% |
| small | cycles | 302,944,696 | 282,853,117 | +6.63% |
| tiny | instructions | 1,584,442,592 | 1,609,870,290 | -1.60% |
| tiny | cache-misses | 1,262,409 | 1,112,501 | +11.87% |
| tiny | cycles | 636,140,345 | 615,568,542 | +3.23% |
| object_tail | instructions | 975,027,725 | 973,977,441 | +0.11% |
| object_tail | cache-misses | 1,915,863 | 1,886,623 | +1.53% |
| object_tail | cycles | 428,945,298 | 425,941,929 | +0.70% |
| repeated | instructions | 459,965,897 | 263,931,877 | +42.62% |
| repeated | cache-misses | 917,280 | 1,118,949 | -21.99% |
| repeated | cycles | 181,703,661 | 143,389,511 | +21.09% |

Other agents also modified and built shared code between frozen
release binaries; whole-binary performance is not isolated proof of
this patch. Live adaptive-hotness integration remains incomplete.

Raw verification evidence: /mnt/kyvelix-builds/agent2-adaptive-arrays-r6c-20261210
