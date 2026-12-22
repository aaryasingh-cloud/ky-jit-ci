# Agent 2 — Round 7: ASCII and single-pass UTF-16 Array.join

Merged on main: 26a039788118c51fe87d7f74a42f4d87a89c09e7 (src/vm/ops_arrays.rs only).

## Change

The live dense-Array.join helper emits ASCII bytes directly as UTF-16
code units. Since valid UTF-8 uses at least as many bytes as UTF-16
code units, ordinary strings do not need an extra UTF-16 count pass
before joining. Near the output allocation bound exact UTF-16 length
remains checked. Non-ASCII and supplementary Unicode preserve semantics.

The existing ordinary-array, descriptor, hole and guest conversion
guards remain unchanged. The canonical resumable VM path remains
available. No changes to shared interpreter, GC, Value representation,
Metal or adaptive controller.

## Correctness

- 12/12 Array Rust unit tests passed; ASCII, combining marks, astral
  characters, nullish values, extreme integers and hole/object fallback.
- Node parity for long, repeated, small ASCII and mixed Unicode fixtures.
- Existing Round 6 Node differential fixtures, moving-GC and Richards pass.

| Targeted Test262 cohort | Before | After |
| --- | ---: | ---: |
| join | 48/48 | 48/48 |
| tostring | 20/22 | 20/22 |
| search | 854/856 | 854/856 |
| mutate | 100/114 | 100/114 |
| copying | 132/136 | 132/136 |
| original | 334/358 | 334/358 |

Every Test262 scenario compared by file and strict mode, with zero
newly failing. Cohorts overlap; this is not a full Test262 sign-off.

## Performance: VM only, pinned CPU4, three perf repetitions

Round 6 SHA256: 012d1efd49b61ce1f05d9c2cef1d419b86f5dfae08fb3e9f978d85612ad7ca1c
Round 7 SHA256: f34d2733cc69e63887ba30d1f227180860d04009de260e16fdbaff93689e7fca
R6 ASCII-repeated memory sample: elapsed_s=0.17 rss_kb=65584
R7 ASCII-repeated memory sample: elapsed_s=0.09 rss_kb=66476
V8 JITless long-ASCII retired instructions: 331353107
V8 JITless repeated-ASCII retired instructions: 376182167

| Workload | Metric | Before | After | Reduction |
| --- | --- | ---: | ---: | ---: |
| ascii_long | instructions | 2,622,118,602 | 2,460,647,277 | +6.16% |
| ascii_long | cache-misses | 3,595,194 | 3,667,804 | -2.02% |
| ascii_long | cycles | 973,597,142 | 935,770,014 | +3.89% |
| ascii_repeated | instructions | 1,424,511,005 | 967,606,995 | +32.07% |
| ascii_repeated | cache-misses | 6,380,641 | 2,315,806 | +63.71% |
| ascii_repeated | cycles | 568,868,848 | 305,750,256 | +46.25% |
| ascii_small | instructions | 1,306,970,504 | 1,264,872,359 | +3.22% |
| ascii_small | cache-misses | 2,604,081 | 2,499,268 | +4.02% |
| ascii_small | cycles | 528,484,213 | 513,392,015 | +2.86% |
| unicode_mixed | instructions | 403,834,956 | 398,432,771 | +1.34% |
| unicode_mixed | cache-misses | 1,571,225 | 1,294,667 | +17.60% |
| unicode_mixed | cycles | 219,698,167 | 199,986,332 | +8.97% |
| long | instructions | 1,485,383,493 | 1,472,140,336 | +0.89% |
| long | cache-misses | 2,192,910 | 2,026,772 | +7.58% |
| long | cycles | 628,705,489 | 607,159,041 | +3.43% |
| small | instructions | 642,899,786 | 642,395,045 | +0.08% |
| small | cache-misses | 1,298,709 | 1,606,653 | -23.71% |
| small | cycles | 282,853,117 | 298,466,282 | -5.52% |
| repeated | instructions | 263,931,877 | 262,570,386 | +0.52% |
| repeated | cache-misses | 1,118,949 | 801,352 | +28.38% |
| repeated | cycles | 143,389,511 | 116,796,593 | +18.55% |
| tiny | instructions | 1,609,870,290 | 1,604,224,358 | +0.35% |
| tiny | cache-misses | 1,112,501 | 1,409,217 | -26.67% |
| tiny | cycles | 615,568,542 | 652,751,560 | -6.04% |
| object_tail | instructions | 973,977,441 | 966,358,721 | +0.78% |
| object_tail | cache-misses | 1,886,623 | 1,745,406 | +7.49% |
| object_tail | cycles | 425,941,929 | 393,744,663 | +7.56% |

Attribution limitation: other agents edited shared main between frozen
binaries. Whole-binary differences may include unrelated changes.
CPU cycles/cache misses can reflect contention. Retired instructions
are the principal admission criterion.

Adaptive-controller hotness is not claimed as live-wired.
Evidence logs: /mnt/kyvelix-builds/agent2-adaptive-arrays-r7-20261210
