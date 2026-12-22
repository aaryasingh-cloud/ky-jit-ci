# Agent 2 — Round 5: primitive equality in packed Array search

**Integrated on main:** 9ce76e895856aedeeec0702a6477419a7c4ed3cd (only src/vm/ops_arrays.rs).

## Change and correctness

The packed Array indexOf/lastIndexOf/includes search fast path now directly
compares Int32, Number/Float, primitive String and Bool values rather than
performing BigInt heap/shape probes on every primitive pair. The guarded
search and original BigInt/exotic generic comparison remain unchanged.
Includes retains SameValueZero (including NaN and signed zero); indexOf and
lastIndexOf retain strict equality; cross-representation numeric equality
is preserved. The original VM continuation handles holes, descriptors,
accessors and Proxy/exotic receivers.

- Array Rust unit tests: 11/11 pass, including added cross-representation
  numeric, NaN, signed-zero, lastIndexOf and hole cases.
- Node-matched fixtures: packed long search, numeric-heavy search,
  165-case mixed matrix, early/small search and object-reference GC stress.
- Edge-case output matches frozen R4; the pre-existing Proxy mismatch
  remains unchanged. JX GC stress remains equivalent to Node.
- Richards VM-only JS2_richards_PASS.

| Targeted Test262 cohort | Before | After |
| --- | ---: | ---: |
| search | 854/856 | 854/856 |
| mutate | 100/114 | 100/114 |
| copying | 132/136 | 132/136 |
| original | 334/358 | 334/358 |

Zero newly failing scenarios in each cohort, compared by file/scenario.
Some cohorts overlap; this is not a full strict VM-only Test262 sign-off.

## Matched VM-only performance

JX_FORCE_VM=1, CPU4 affinity, 3 perf-stat repetitions per workload.
Other agents built concurrently; wall-time and cycles are noisy.
Before frozen SHA256: fdff947b58b565b53ee67dc791b7a589aa5be41a68ce9417f3e7b8696fb22a9d
After frozen SHA256: 45b6852fc5242dde5d5ffaba57bb2f3e41832b334719067210279301b1bf00c9

| Workload | Metric | Before | After | Improvement |
| --- | --- | ---: | ---: | ---: |
| numeric | instructions | 1,637,664,435 | 1,282,065,036 | +21.71% |
| numeric | cache-misses | 1,638,820 | 1,470,008 | +10.30% |
| numeric | cycles | 639,952,775 | 536,079,433 | +16.23% |
| packed | instructions | 1,464,538,740 | 1,170,244,547 | +20.09% |
| packed | cache-misses | 1,472,961 | 1,339,977 | +9.03% |
| packed | cycles | 559,231,988 | 475,415,754 | +14.99% |
| small | instructions | 2,055,023,931 | 2,029,346,080 | +1.25% |
| small | cache-misses | 2,146,974 | 2,349,867 | -9.45% |
| small | cycles | 813,795,903 | 824,872,656 | -1.36% |
| early | instructions | 162,239,957 | 161,842,372 | +0.25% |
| early | cache-misses | 754,263 | 773,777 | -2.59% |
| early | cycles | 106,076,464 | 106,400,138 | -0.31% |

**Attribution caveat:** other agents edited shared modules between frozen
release builds; whole-binary differences are not isolated proof of this
one patch. The adaptive controller is still not wired to live bytecode
execution in the latest source audit. This report does not claim otherwise.

Raw unit, Node parity, GC, Test262 and perf logs: /mnt/kyvelix-builds/agent2-adaptive-arrays-r5-20261210
