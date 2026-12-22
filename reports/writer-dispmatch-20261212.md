# STATUS — VM Tier-0 dispatch: `decoded_epoch` census-ordered arm reorder

**Date:** 2026-12-12 · **Area:** `src/vm/interpreter.rs`, `tests/vm_bytecode.rs`
**Verdict:** change lands (exact), gate VERDICT OK, 0 newly-failing, kernels exact,
census identical. Perf-neutral — see finding below.

---

## 1. Finding — the dispatch is ALREADY a computed jump table

Disassembly of `Interpreter::decoded_epoch` (baseline binary, `objdump`) shows the
inline `match di.op` lowers to a jump table, not a comparison chain:

```
movzbl %r15b,%r12d            ; opcode (zero-extended)
cmpb   $0x0,0xe7(%rsp)        ; JX_VM_OPCOUNTS gate
je     skip
lock   incq (%rax,%r12,8)     ; per-op census (only when gated on)
skip:
cmp    $0x70,%r15b            ; range check: opcode <= 112 ?
ja     delegate               ; opcodes >= 113 -> canonical dispatcher (predicted)
lea    <table>,%rcx
movslq (%rcx,%r12,4),%rax     ; table[opcode]  (113-entry table, opcodes 0..112)
add    %rcx,%rax
jmp    *%rax                  ; computed jump
```

**Consequence:** the jump table is indexed by opcode value, so **match-arm source
order is irrelevant to dispatch cost**. The ~22% self-time attributed to
`decoded_epoch` is inlined arm-body work plus the 20-byte `DecodedInstr` fetch
(which spills `dst/a/b/aux` to stack under register pressure), not dispatch
branching. There is no per-op comparison chain to shorten.

## 2. Census — Richards-50k (`JX_VM_OPCOUNTS`, ~68.4M instrs)

| rank | opcode | count | % | inline arm? |
|---|---|---|---|---|
| 1 | GetPropConst | 9,745,205 | 14.24% | yes |
| 2 | Undef | 5,025,044 | 7.34% | yes (Undef/Null/Bool/Tdz) |
| 3 | SetPropConst | 7,510,128 | 10.97% | yes |
| 4 | Jmp | 5,960,067 | 8.71% | yes (Jmp/LoopPoll) |
| 5 | Jcc | 3,790,080 | 5.54% | yes |
| 6 | Not | 3,790,078 | 5.54% | yes |
| 7 | Null | 3,270,052 | 4.78% | yes |
| 8 | Const | 3,030,058 | 4.43% | yes |
| 9 | Mov | 2,865,124 | 4.19% | yes |
| 10 | GetThis | 2,650,036 | 3.87% | yes |
| — | Str | 2,475,171 | 3.62% | yes |
| — | Add | 2,025,001 | 2.96% | yes |
| — | StrictEq | 1,974,997 | 2.89% | yes |
| — | Mod | 1,099,995 | 1.61% | yes |
| — | StrictNe | 715,028 | 1.04% | yes |
| — | Bool | 700,012 | 1.02% | yes |
| — | GetProp | 450,018 | 0.66% | yes |
| — | LoopPoll | 435,028 | 0.64% | yes |
| — | Ge | 400,036 | 0.58% | yes |
| — | Gt | 350,001 | 0.51% | yes |
| DELEGATED (hit wildcard) | Ret | 3,400,036 | 4.97% | no |
| DELEGATED | GetEnvStrict | 2,475,056 | 3.62% | no |
| DELEGATED | CallMethodConst | 1,950,009 | 2.85% | no (opcode 113, `ja` fast path) |
| DELEGATED | CallThis | 1,100,012 | 1.61% | no |
| DELEGATED | ToPropKey / CheckBase / Call | ~1.25M | ~1.8% | no |

Delegated opcodes are already O(1): opcodes ≥ 113 take the predicted `ja`; the rest
land on a table slot pointing at the delegate. So neither reordering nor a "denser"
table can help — the dispatch is already optimal.

## 3. Change

Reordered the 22 inline arms of `match di.op` in `decoded_epoch` into census order
(hottest first), wildcard `_` kept last. Verified a **pure permutation** of the
original file (identical sorted-line multiset, braces 2546/2546, same line count) —
so the reorder selects the identical arm for every opcode by construction. Each
arm's leading doc-comment moved with it.

`tests/vm_bytecode.rs` — 2 new end-to-end tests (real parse→lower→VM path via
`run_exact`) pinning the census-hottest inline opcodes:
`decoded_epoch_census_ordered_dispatch_is_exact` (148222),
`decoded_epoch_const_values_and_closure_are_exact` (1).

## 4. A/B — frozen pair, min-of-5, interleaved (`taskset -c 10`, `perf stat`)

| probe | side | instructions | cycles | wall_ms | checksum |
|---|---|---|---|---|---|
| richards-5k | base | 3,692,547,729 | 1,561,374,031 | 489 | 1048807080 |
| richards-5k | treat | 3,691,300,143 | 1,575,292,961 | 494 | 1048807080 |
| richards-50k | base | 35,743,650,013 | 15,044,839,352 | 4585 | 1897599992 |
| richards-50k | treat | 35,728,215,474 | 14,844,060,132 | 4587 | 1897599992 |

Deltas (treat − base):

| probe | instructions | cycles | wall |
|---|---|---|---|
| richards-5k | −0.034% | +0.891% | +1.022% |
| richards-50k | −0.043% | −1.335% | +0.044% |

**Neutral within run-to-run noise.** Instructions −0.03/−0.04% (inside the ±0.5%
HashMap-seed variation the sibling reports document). Cycles move in OPPOSITE
directions on the two probes (+0.89% / −1.34%) — the signature of noise, not a real
effect (cycles swing ±3% on this shared box). Checksums identical on every run.
This is exactly what §1 predicts: a jump-table dispatch is source-order-independent.

## 5. Code size

`decoded_epoch` symbol: 24,106 → 24,364 bytes (**+258 bytes, +1.07%**) — an LLVM
block-layout artifact of the reorder, ~4 cache lines on a 24 KB function.

## 6. Gates

- `regress_gate.py --jx jx-treat --kernel-timeout 240`: PASS=1092 FAIL=8 (99.27%),
  **newly-failing: 0**, **VERDICT: OK**. (3 "newly-passing" are pre-existing baseline
  drift, identical on both arms.)
- Kernels (treat): fib=832040, mandelbrot=97350000, spectral=0, fannkuch=−29539,
  nbody=−5902 — **all exact**.
- Census: base vs treat **identical** (43 opcodes, empty diff).
- `cargo test --test vm_bytecode`: **141 passed / 0 failed** (139 pre-existing + 2 new),
  including the pre-existing `predecode_epoch_matches_the_canonical_dispatcher` and
  `predecode_hoisted_epoch_matches_the_canonical_dispatcher`.
- Full chunked suite (strict VM-only, `strict_full_campaign.py`): partial differential
  on the common 5,471-scenario prefix — **0 pass→fail, 0 fail→pass, 0 transitions,
  0 row misalignment** (byte-identical outcomes). Interim treat-arm progress
  (5 s timeout): 11,008 / 104,193 done, pass=10,246 / fail=482 / unverified=280.

**On the absolute count:** the controller's 101,683 / 104,193 reference uses a
longer per-scenario timeout; a 5 s-timeout run is stricter (more `timeout`/
`unverified` rows) so its absolute pass total is not directly comparable. The
change is behaviour-identical (pure permutation, §3), so under any fixed
configuration the count is unchanged from baseline — the rigorous no-regression
metric is the row-by-row differential, which is 0.

## 7. Conclusion

The dispatch is already a computed jump table (verified in §1). Reordering the arms
by census is **exact and perf-neutral** and costs +258 bytes of code — it does not
reduce per-op dispatch cost, because there is no comparison chain to shorten. The
~22% `decoded_epoch` self-time is arm-body work plus the `DecodedInstr` fetch spill,
not dispatch branching. Any future dispatch-cost work should target the fetch spill
or the arm bodies, not arm order.