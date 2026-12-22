# Agent 2 — Unicode Array.toSorted Round 10: three rejected candidates

**Disposition: REJECTED / NOT MERGED.** The preregistered Unicode-long
benchmark required at least a 5.00% reduction in retired instructions
versus the frozen Round 9 release. All three candidates passed targeted
correctness, but all three missed this gate. Threshold unchanged.

## Frozen candidate binaries

| Candidate | Algorithm | SHA256 |
| --- | --- | --- |
| Round 9 baseline | Verified ASCII sort | ada39506d68a30fd2ddd7975c16b51153c3aab3f46b0398c1a54c69b929671aa |
| 10A | Direct UTF-16 iterator comparisons | fac3efdd0da5bbf06ad7ea54ec6c47059313e93e1fd4e37eff337dfebf877da6 |
| 10B | Single contiguous UTF-16 key buffer | 22089d0f3754c62bc7b6257a3cbe37770b65c090dfeb95752a3f9dcab70849ec |
| 10C | Fused eligibility scan and compact 12-byte u32 sort keys | fbc232b5adf5ea307bb895106a9b51c661258193ebbfdaed0e8ab429cb19b7c0 |

## VM-only performance

CPU4 pinned, three perf-stat repetitions; values are retired instructions.

| Workload | Round 9 | 10A | 10B | 10C |
| --- | ---: | ---: | ---: | ---: |
| unicode_repeated | 520,488,939 | 379,310,929 | 294,753,762 | 301,304,705 |
| unicode_long | 2,843,458,037 | 2,754,950,506 | 2,707,255,563 | 2,716,224,581 |

| Candidate | Repeated reduction | Long reduction | Admission |
| --- | ---: | ---: | --- |
| 10A | +27.12% | +3.11% | **REJECTED** |
| 10B | +43.37% | +4.79% | **REJECTED** |
| 10C | +42.11% | +4.47% | **REJECTED** |

The construction-only Unicode-long fixture retired
2,621,112,608 instructions versus
2,843,458,037 with sorting on Round 9.
Most of the whole-program cost is outside sort; changes to the sort
algorithm alone cannot readily meet the fixed long-workload target.

## Correctness evidence for each of 10A, 10B and 10C

- 14/14 Array Rust tests, 7/7 adaptive tests and 3/3 GC relocation
  unit checks passed for the tested revisions.
- Node differential fixtures matched for Unicode UTF-16 code-unit order,
  astral emoji versus BMP/private-use code points, randomized Unicode,
  long shared-prefix fallback, preserved ASCII, getters, inherited holes
  and custom-comparator fallbacks.
- Both independent moving-GC fixtures completed eight collections and
  eight compactions per candidate.
- Strict VM-only Richards remained JS2_richards_PASS.

| Targeted Test262 cohort | Round 9 | 10A | 10B | 10C |
| --- | ---: | ---: | ---: | ---: |
| tosorted | 40/42 | 40/42 | 40/42 | 40/42 |
| sort | 107/107 | 107/107 | 107/107 | 107/107 |
| join | 48/48 | 48/48 | 48/48 | 48/48 |
| tostring | 20/22 | 20/22 | 20/22 | 20/22 |
| search | 854/856 | 854/856 | 854/856 | 854/856 |
| mutate | 100/114 | 100/114 | 100/114 | 100/114 |
| copying | 132/136 | 132/136 | 132/136 | 132/136 |
| original | 334/358 | 334/358 | 334/358 | 334/358 |

Every targeted (file,strictness-mode) scenario retained a passing status;
cohorts overlap and do not imply full-suite compliance.

## Source preservation and follow-up

No Round 10 runtime source was committed. The original verified Round 9
Array implementation is restored. Rejected source patches, frozen binaries,
perf counters, Test262 results and GC logs remain on the VPS:
/mnt/kyvelix-builds/agent2-adaptive-arrays-r10-20261210
/mnt/kyvelix-builds/agent2-adaptive-arrays-r10b-20261210
/mnt/kyvelix-builds/agent2-adaptive-arrays-r10c-20261210
Round 10C tested source SHA256: d4eb62a3f36443eb34495af5fc98942b2acc6a0aa2910549b51c76a50c475333
Round 10C source patch SHA256: 90a465dbcebeb22353af64ad921e8a7a31828ae61202d5b7cda397075225e75b

Next engineering effort should focus on the larger VM array-construction
and dispatch costs coordinated with the owners of shared bytecode/Value
code. A sort-dominated microbenchmark may be useful as a separate,
predeclared performance objective with whole-program regression limits.

Other agents change shared main; whole-binary attribution has that limit.
