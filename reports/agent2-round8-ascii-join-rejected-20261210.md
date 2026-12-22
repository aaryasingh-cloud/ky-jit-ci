# Agent 2 — Round 8 ASCII direct-String trial rejected (2026-12-10)

**REJECTED — NOT MERGED.** The candidate passed targeted correctness
but failed its preregistered 5% retired-instruction improvement threshold
on the construction-heavy nullable-ASCII benchmark (actual: 3.11%).
The runtime patch is preserved on the build SSD and reverted from main.

## Trial

The guarded Array.join path handled arrays with >=16 own primitive
ASCII String/null/undefined elements and an ASCII separator by assembling
the result directly as a UTF-8 String, avoiding the UTF-16 intermediate.
Non-ASCII, numeric, holes, accessors and guest coercion kept the old path.
No shared VM, Value, GC, SPP or Metal source edits.

Round 7 binary SHA256: f34d2733cc69e63887ba30d1f227180860d04009de260e16fdbaff93689e7fca
Round 8 candidate SHA256: b489d848608d06a43ba03aaeb99e86a01effa75ecbc3d0f7b2860bf08c2f6481
Round 8 trial source SHA256: bb6d02d357e6e541aa0d468ce6cc8240b970ba3ca3b25c0b75898d2b618a28a6

## Correctness: candidate only

- Rust Array unit tests 12/12; adaptive controller 7/7;
  moving-GC relocation 3/3.
- 21 Node differential fixtures, including ASCII nullish/control chars,
  Unicode, 8,800,019-character string, accessor/descriptor callbacks.
- Two GC stress fixtures each collected and compacted 6 times.
- Strict VM-only Richards: JS2_richards_PASS.

| Official targeted Test262 cohort | Round 7 | Round 8 |
| --- | ---: | ---: |
| join | 48/48 | 48/48 |
| tostring | 20/22 | 20/22 |
| search | 854/856 | 854/856 |
| mutate | 100/114 | 100/114 |
| copying | 132/136 | 132/136 |
| original | 334/358 | 334/358 |

All scenario identities matched and there were zero new failures.
The cohorts overlap and do not constitute a full Test262 sign-off.

## Performance: JX_FORCE_VM, pinned CPU4, three perf repetitions

| Workload | Round 7 instructions | Round 8 instructions | Change |
| --- | ---: | ---: | ---: |
| ascii_long | 2,460,647,277 | 2,264,128,282 | +7.99% reduction |
| ascii_repeated | 967,606,995 | 497,837,499 | +48.55% reduction |
| ascii_separator | 621,263,740 | 371,607,496 | +40.19% reduction |
| ascii_nullable | 4,672,612,442 | 4,527,248,270 | +3.11% reduction |
| ascii_small | 1,264,872,359 | 1,267,899,241 | -0.24% reduction |
| unicode_mixed | 398,432,771 | 397,559,535 | +0.22% reduction |
| long | 1,472,140,336 | 1,471,820,094 | +0.02% reduction |
| small | 642,395,045 | 642,772,720 | -0.06% reduction |
| tiny | 1,604,224,358 | 1,604,435,716 | -0.01% reduction |
| object_tail | 966,358,721 | 966,026,763 | +0.03% reduction |
| repeated | 262,570,386 | 263,904,346 | -0.51% reduction |

**Gate failure:** nullable-ASCII only +3.11% reduction (<5%).
Other observed wins were +7.99% long ASCII, +48.55% repeated ASCII,
and +40.19% ASCII-separator. Neither positive local results nor
passing correctness override the rejected admission.

## Memory samples (single-run RSS, not robust enough for a memory claim)

- Nullable R7: elapsed_s=0.56 rss_kb=83072
- Nullable R8: elapsed_s=0.51 rss_kb=83584
- Repeated R7: elapsed_s=0.10 rss_kb=65172
- Repeated R8: elapsed_s=0.07 rss_kb=66092

No peak-RSS improvement established.

## Root cause and next focus

Constructing the nullable arrays alone: 4,349,239,478
instructions vs 4,672,612,442 for complete
construction+join on frozen R7; roughly 93% is outside join.
A limited 63-sample perf profile identified decoded_epoch, Value::clone,
malloc, and own-field/store machinery as leading CPU contributors.
These shared-runtime components are under Agent 1 / other ownership.
For future trials, benchmark isolated joins and preserve a separate
whole-program regression gate, with admission thresholds fixed up front.

Frozen candidate, logs, flame samples and rejected source diff:
/mnt/kyvelix-builds/agent2-adaptive-arrays-r8-20261210

All whole-binary comparisons may include unrelated agents commits.
Source rollback preserves the last verified Round 7 release.
