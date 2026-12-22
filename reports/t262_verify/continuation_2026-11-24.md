# November 24 continuation: live integration checkpoint

Baseline: fixed round baselines in /tmp/jx-next7k-verify-expanded.py. Latest completed valid comparison by wave number, not a consolidated run. Tests are strict/default executions, not necessarily distinct files.

| Suite | Executions | Passed | Gained | Regressed | Net | Evidence |
|---|---:|---:|---:|---:|---:|---|
| Array | 6119 | 5358 | 162 | 0 | 162 | jx-next7k-wave7-stats.json |
| AsyncDisposableStack | 208 | 176 | 176 | 0 | 176 | jx-next7k-wave2-stats.json |
| Date | 1220 | 1176 | 674 | 0 | 674 | jx-next7k-wave5-stats.json |
| DisposableStack | 186 | 174 | 174 | 0 | 174 | jx-next7k-wave2-stats.json |
| Function | 893 | 658 | 32 | 4 | 28 | jx-next7k-wave6-stats.json |
| Iterator | 1368 | 1144 | 38 | 0 | 38 | jx-next7k-wave2-stats.json |
| JSON | 332 | 308 | 118 | 0 | 118 | jx-next7k-wave2-stats.json |
| Map | 405 | 343 | 24 | 0 | 24 | jx-next7k-wave2-stats.json |
| Math | 654 | 642 | 74 | 0 | 74 | jx-next7k-wave2-stats.json |
| Object | 6802 | 6320 | 300 | 4 | 296 | jx-next7k-wave7-stats.json |
| Promise | 1458 | 1378 | 186 | 0 | 186 | jx-next7k-wave2-stats.json |
| Proxy | 608 | 463 | 6 | 0 | 6 | jx-next7k-wave2-stats.json |
| Reflect | 306 | 274 | 26 | 0 | 26 | jx-next7k-wave2-stats.json |
| Set | 764 | 659 | 30 | 0 | 30 | jx-next7k-wave2-stats.json |
| Uint8Array | 140 | 128 | 108 | 0 | 108 | jx-next7k-wave5-stats.json |
| WeakMap | 281 | 248 | 12 | 0 | 12 | jx-next7k-wave2-stats.json |
| WeakSet | 170 | 148 | 6 | 0 | 6 | jx-next7k-wave2-stats.json |
| buffers | 6884 | 5571 | 849 | 8 | 841 | jx-next7k-wave6-stats.json |
| core | 7033 | 5674 | 192 | 575 | -383 | jx-next7k-wave6-stats.json |
| errors | 468 | 269 | 44 | 1 | 43 | jx-next7k-wave7-stats.json |
| intl | 1570 | 896 | 28 | 0 | 28 | jx-next7k-wave2-stats.json |
| intl-extra | 1090 | 257 | 112 | 5 | 107 | jx-next7k-wave12-stats.json |
| intl-temporal | 4080 | 3688 | 12 | 0 | 12 | jx-next7k-wave13-stats.json |
| language-class | 16906 | 15057 | 194 | 10 | 184 | jx-next7k-wave7-stats.json |
| language-functions | 2332 | 2006 | 72 | 0 | 72 | jx-next7k-wave12-stats.json |
| language-iteration | 6733 | 5052 | 159 | 3 | 156 | jx-next7k-wave7-stats.json |
| language-lexical | 3610 | 3450 | 139 | 0 | 139 | jx-next7k-wave13-stats.json |
| language-object | 4029 | 3559 | 154 | 1 | 153 | jx-next7k-wave7-stats.json |
| language-operators | 2495 | 2257 | 7 | 6 | 1 | jx-next7k-wave13-stats.json |
| language-other | 1658 | 1123 | 3 | 1 | 2 | jx-next7k-wave7-stats.json |
| misc-builtins | 1919 | 947 | 37 | 12 | 25 | jx-next7k-wave7-stats.json |
| temporal | 9232 | 8780 | 84 | 0 | 84 | jx-next7k-wave13-stats.json |

Cumulative mixed-checkpoint result: 4232 gains, 630 regressions, +3602 net across 91953 executions. No unverified gain credited.

Duration focused Wave 10 -> 12: 925 -> 996 / 1134, 71 gains, zero losses. These overlap full Temporal comparisons and are not added separately.
Wave 13 restored all prior strict two-name loop destructuring regressions in both Temporal suites. Core Temporal 8780/9232 (+84 net); Intl Temporal 3688/4080 (+12 net), both zero baseline regressions.
Regression gate Wave 13: 945/1100; +75/-3 vs fixed gate baseline, five kernel checksums correct, verdict REGRESSION. No release performance claim.

Live source edits: Temporal relativeTo preparation and options ordering; parser keeps PatternDecl for two-name arrays; regression parser test; joint Iterator.zip/zipKeyed implementation; narrow build-blocker fixes in concurrent lowerer. Uncommitted to preserve other agents' hunks. No harness or Test262 source changes.
Pending: Wave 13 remaining language-iteration run (job nkdhbdw9ps); Wave 15 joint-iterator build/verification (job le5m2lyn0n), prior zip baseline 26/164. Do not credit pending results.


## Continuation through 2026-11-24T13:22:07.358767+00:00

Completed valid mixed-checkpoint comparisons: **4796 net** (5479 gains, 683 losses), 2204 remaining toward +7000, 99717 executions. Latest valid result by wave number per disjoint group; not a consolidated clean run.

| Group | Executions | Passed | Gains | Losses | Net | Evidence |
|---|---:|---:|---:|---:|---:|---|
| Array | 6119 | 5358 | 162 | 0 | 162 | jx-next7k-wave16-stats.json |
| AsyncDisposableStack | 208 | 176 | 176 | 0 | 176 | jx-next7k-wave2-stats.json |
| Date | 1220 | 1176 | 674 | 0 | 674 | jx-next7k-wave5-stats.json |
| DisposableStack | 186 | 174 | 174 | 0 | 174 | jx-next7k-wave2-stats.json |
| Function | 893 | 658 | 32 | 4 | 28 | jx-next7k-wave6-stats.json |
| Iterator | 1368 | 1264 | 158 | 0 | 158 | jx-next7k-wave17-stats.json |
| JSON | 332 | 308 | 118 | 0 | 118 | jx-next7k-wave2-stats.json |
| Map | 405 | 343 | 24 | 0 | 24 | jx-next7k-wave2-stats.json |
| Math | 654 | 642 | 74 | 0 | 74 | jx-next7k-wave2-stats.json |
| Object | 6802 | 6503 | 479 | 0 | 479 | jx-next7k-wave16-stats.json |
| Promise | 1458 | 1378 | 186 | 0 | 186 | jx-next7k-wave2-stats.json |
| Proxy | 608 | 463 | 6 | 0 | 6 | jx-next7k-wave2-stats.json |
| Reflect | 306 | 274 | 26 | 0 | 26 | jx-next7k-wave2-stats.json |
| Set | 764 | 659 | 30 | 0 | 30 | jx-next7k-wave2-stats.json |
| Uint8Array | 140 | 128 | 108 | 0 | 108 | jx-next7k-wave5-stats.json |
| WeakMap | 281 | 248 | 12 | 0 | 12 | jx-next7k-wave2-stats.json |
| WeakSet | 170 | 148 | 6 | 0 | 6 | jx-next7k-wave2-stats.json |
| buffers | 6884 | 5635 | 905 | 0 | 905 | jx-next7k-wave17-stats.json |
| core | 7033 | 5674 | 192 | 575 | -383 | jx-next7k-wave6-stats.json |
| errors | 468 | 269 | 44 | 1 | 43 | jx-next7k-wave7-stats.json |
| intl | 1570 | 928 | 60 | 0 | 60 | jx-next7k-wave16-stats.json |
| intl-extra | 1090 | 266 | 120 | 4 | 116 | jx-next7k-wave16-stats.json |
| intl-fallback-symbol | 4 | 0 | 0 | 0 | 0 | jx-next7k-wave18-stats.json |
| intl-temporal | 4080 | 3688 | 12 | 0 | 12 | jx-next7k-wave13-stats.json |
| language-class | 16906 | 15242 | 389 | 20 | 369 | jx-next7k-wave17-stats.json |
| language-functions | 2332 | 2010 | 76 | 0 | 76 | jx-next7k-wave17-stats.json |
| language-iteration | 6733 | 5423 | 555 | 28 | 527 | jx-next7k-wave18-stats.json |
| language-lexical | 3610 | 3451 | 140 | 0 | 140 | jx-next7k-wave17-stats.json |
| language-modules-uncovered | 3443 | 1385 | 26 | 22 | 4 | jx-next7k-wave18-stats.json |
| language-object | 4029 | 3669 | 267 | 4 | 263 | jx-next7k-wave16-stats.json |
| language-operators | 2495 | 2257 | 7 | 6 | 1 | jx-next7k-wave13-stats.json |
| language-other | 1658 | 1123 | 3 | 1 | 2 | jx-next7k-wave7-stats.json |
| language-syntax-uncovered | 4317 | 3975 | 117 | 6 | 111 | jx-next7k-wave18-stats.json |
| misc-builtins | 1919 | 947 | 37 | 12 | 25 | jx-next7k-wave7-stats.json |
| temporal | 9232 | 8780 | 84 | 0 | 84 | jx-next7k-wave13-stats.json |

Wave19 smoke passed: async iterator identity, sync iterator absent, yield precedence, async generator FIFO results 10/20/3, Atomics FIFO wake and timeout. Gate 946/1100, 3 new failures, 5/5 kernel checksums match; not clean and not a speed benchmark. SHA256 9fb6107fec1bfa6e44e8cf3cc94a2b74cdc7c021d3cc9574acace7c55337f895.

Live edits: preserve for-await AST flag, reference Promise-driven suspended loop/async-generator continuation, async iterator prototype, yield precedence, primitive Number/BigInt property lookups and numeric conversions, guarded dense array writes, actual Atomics waitAsync waiter queue, zipKeyed null prototype. No test or harness changes. No wholesale commits of concurrent agent hunks.

Outstanding actual jobs: wave19 verification 72vlkqa9nn; wave16/17 core checks; module loader s1y96mw4dx; async delegation jj90rpaotc; continuing VM/RegExp/Intl agents. Unfinished suite results not credited.

### 2026-11-24T13:36:54.402050+00:00 — bounded audit and wave20/21

Latest completed per-group comparisons: 6199 gained, 685 regressed, net +5514, 1486 remaining. Mixed frozen checkpoints, not one consolidated result.

Full frozen wave19 audit: 40/154 shards, {'passed': 23390, 'failed': 3587, 'host_failure': 1211, 'executions': 26977, 'timeout': 21}. Full audit has a distinct 10s timeout; do not add it to the incremental 6s tally. Job bmg21cfuun, output /mnt/temp/jx-test262-full-wave19-20261124.

Live main edits: direct ordinary descriptor reads; native Error/AggregateError construction and prototypes; WeakRef/FinalizationRegistry registration slots (no collector); actual Array.prototype array exotic, inherited methods and literal/rest allocation links, ordinary Set semantics, guarded dense truncation. Wave20 build frozen, verification job rxhsnww3dg. Wave21 build shtfyr1y50; smoke-gated verification z7t0b70gru. Pending work is not credited. Cancelled duplicate older wave16/17 core runs only; preserved completed results. No suite modifications.

### 2026-11-24T14:10:27.624734+00:00 — 7k mixed checkpoint milestone

Accepted checkpoint ledger: 7687 gained, 686 regressed, net +7001; target +7000. Reproduce using reports/t262_verify/accepted_7k_ledger.py. 35 groups plus exact nonoverlapping core and class partitions; every completed observed scenario, including failures, is counted. Not a single binary consolidated validation.

Live changes: bound callable internals and closure descriptors, function and constructor default parameter initialization, async arrow markers, escaped class field ASI, Temporal Duration.with and rounding options, primitive numeric hot paths. Constructor changes in wave32 still require build/smoke. Rejected wave28 template experiment caused 2700 Temporal regressions and was reverted; raw results retained. Rebuilt wave29 Temporal 8844/9232 and intl Temporal 3688/4080, zero new regressions relative to round baseline. Wave29 SHA256 cfad1240f69bca97abef2d0b33c70e4c263014d1f5a625425960c97037ac3eaf. Gate 948/1100, +78/-3 vs gate baseline, 5/5 checksums, VERDICT REGRESSION. No Test262 edits.

Full audit still uses frozen wave19, 10s timeout, separate from the 6s comparative ledger. At 14:10 UTC 41/154 shards, 27677 scenarios, 23991 passed, 3686 failed, 58 timeouts; zero kernel OOM events observed. Active jobs: gen29 uneaojp51e, classparams29 0x85x39efc, wave32 build 15sjaxwwt8, wave33 ql19hrma0r, full audit bmg21cfuun. Pending results not credited.
