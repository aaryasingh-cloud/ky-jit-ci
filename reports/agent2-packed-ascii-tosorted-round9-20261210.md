# Agent 2 — Round 9: packed ASCII Array.toSorted fast path

Merged on main: 0d720cc1d178d0dd009a681c4f7c11ccca0258ce (src/vm/ops_arrays.rs only).

## Design and semantic proof

After the observable length and comparator checks, if an ordinary
Array has at least 16 elements and every index has a real own data slot,
and every slot is an ASCII String or undefined, clone its backing values
and use stable bytewise String comparison directly. UTF-8 byte order and
UTF-16 code-unit order coincide for ASCII strings, with undefined sorted
after all defined strings. This skips per-element indexed property
lookup and Vec<u16> key allocation. No guest callbacks can be skipped.
Holes, indexed descriptors, Unicode strings, custom comparators,
ordinary array-likes, and exotic receivers retain the existing path.

## Correctness

- 13/13 Rust Array unit tests passed, including source preservation,
  undefined order, Unicode fallback and existing packed operations.
- Adaptive controller and moving-GC relocation unit tests preserved.
- Node parity for repeated, long, short, undefined, Unicode and
  randomized boundary fixtures. Moving-GC stress ran real compactions.
- VM-only JS2_richards_PASS preserved.

| Targeted Test262 cohort | Before | After |
| --- | ---: | ---: |
| tosorted | 40/42 | 40/42 |
| sort | 107/107 | 107/107 |
| join | 48/48 | 48/48 |
| tostring | 20/22 | 20/22 |
| search | 854/856 | 854/856 |
| mutate | 100/114 | 100/114 |
| copying | 132/136 | 132/136 |
| original | 334/358 | 334/358 |

Every scenario is keyed by file and strict/default mode; no newly
failing scenarios. Cohorts overlap; not a full Test262 release signoff.

## Matched VM-only performance

JX_FORCE_VM=1; taskset CPU4; three perf-stat repetitions.
Frozen Round 7 reference SHA256: f34d2733cc69e63887ba30d1f227180860d04009de260e16fdbaff93689e7fca
Frozen Round 9 candidate SHA256: ada39506d68a30fd2ddd7975c16b51153c3aab3f46b0398c1a54c69b929671aa

| Workload | Counter | Before | After | Reduction |
| --- | --- | ---: | ---: | ---: |
| ascii_repeated | instructions | 1,058,105,669 | 402,244,917 | +61.98% |
| ascii_repeated | cache-misses | 5,067,868 | 3,123,210 | +38.37% |
| ascii_repeated | cycles | 432,259,732 | 235,095,996 | +45.61% |
| ascii_long | instructions | 4,368,183,321 | 4,012,415,990 | +8.14% |
| ascii_long | cache-misses | 5,464,792 | 5,161,053 | +5.56% |
| ascii_long | cycles | 1,734,325,090 | 1,559,656,624 | +10.07% |
| ascii_small | instructions | 1,376,309,575 | 1,396,235,890 | -1.45% |
| ascii_small | cache-misses | 2,638,359 | 2,760,462 | -4.63% |
| ascii_small | cycles | 541,486,024 | 555,074,512 | -2.51% |
| ascii_undef | instructions | 645,330,047 | 295,657,616 | +54.19% |
| ascii_undef | cache-misses | 1,957,251 | 1,557,811 | +20.41% |
| ascii_undef | cycles | 275,312,512 | 173,878,435 | +36.84% |
| mixed | instructions | 323,916,328 | 320,892,595 | +0.93% |
| mixed | cache-misses | 1,413,545 | 1,389,120 | +1.73% |
| mixed | cycles | 174,713,469 | 179,267,306 | -2.61% |

V8 JITless reference instructions for ASCII repeated: 514404910
V8 JITless reference instructions for ASCII long: 631040266
R7 repeated RSS single sample: elapsed_s=0.13 rss_kb=84992
R9 repeated RSS single sample: elapsed_s=0.07 rss_kb=80256
R7 long RSS single sample: elapsed_s=0.53 rss_kb=88192
R9 long RSS single sample: elapsed_s=0.46 rss_kb=83072

Multiple agents edit and compile shared main; whole-binary performance
can include unrelated changes. Cache misses and cycles also reflect
machine contention. Retired instructions are the primary admission metric.
No overall engine or peak memory efficiency claim is implied.
Evidence directory: /mnt/kyvelix-builds/agent2-adaptive-arrays-r9-20261210
