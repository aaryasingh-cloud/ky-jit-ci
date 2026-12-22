# Next 7k compatibility round — checkpoint 2 (2026-11-24)

Target: +7000 net newly passing executions beyond the preceding frozen gate baseline. Not yet achieved.

Runtime implementation commit: `66e2b81`. The integrated binary also contains the concurrent agents’ uncommitted source edits. Binary hash identifies the tested build, not the commit alone.

Binary: `/mnt/temp/jx-next7k-checkpoint2-20261124`
SHA256: `df252d652a4f54e87a40d2dc945f446081deafda6df778649648921e9e64b8a8`

| Suite | Baseline passing | Current passing | Total executions | Gains | Regressions | Net |
|---|---:|---:|---:|---:|---:|---:|
| Object | 6024 | 6088 | 6802 | 64 | 0 | 64 |
| Array | 5196 | 5314 | 6119 | 118 | 0 | 118 |
| Math | 568 | 642 | 654 | 74 | 0 | 74 |
| Promise | 1192 | 1378 | 1458 | 186 | 0 | 186 |
| Set | 629 | 659 | 764 | 30 | 0 | 30 |
| Reflect | 248 | 274 | 306 | 26 | 0 | 26 |
| Map | 319 | 343 | 405 | 24 | 0 | 24 |
| Proxy | 457 | 463 | 608 | 6 | 0 | 6 |
| Iterator | 1106 | 1144 | 1368 | 38 | 0 | 38 |
| intl-temporal | 3676 | 3676 | 4080 | 0 | 0 | 0 |
| temporal | 8696 | 8696 | 9232 | 0 | 0 | 0 |
| intl | 868 | 896 | 1570 | 28 | 0 | 28 |
| buffers | 4730 | 4888 | 6884 | 158 | 0 | 158 |
| Date | 502 | 1176 | 1220 | 674 | 0 | 674 |
| JSON | 190 | 308 | 332 | 118 | 0 | 118 |
| Function | 630 | 650 | 893 | 20 | 0 | 20 |
| WeakMap | 236 | 248 | 281 | 12 | 0 | 12 |
| WeakSet | 142 | 148 | 170 | 6 | 0 | 6 |
| DisposableStack | 0 | 174 | 186 | 174 | 0 | 174 |
| AsyncDisposableStack | 0 | 176 | 208 | 176 | 0 | 176 |
| Uint8Array | 20 | 124 | 140 | 104 | 0 | 104 |

Verified subtotal: +2036 net over 43680 executions in 21 completed suites. 2036 gains, 0 regressions.

Prior 14-suite baseline: `/tmp/jx-next5000-gate-stats.json`. New suite baseline logs: `/tmp/jx-next7k-base-*.log`.
Exact comparison: `/tmp/jx-next7k-wave2-stats.json`. Wave 1: `/tmp/jx-next7k-wave1-stats.json` (11,007 executions, +1050 net, 2 JSON regressions). Wave 2 supersedes Wave 1 for overlapping suites.
Full cross-suite comparison and regression gate job: `di8wjc0kri`. Core suite and fixed gate pending at report creation.
Focused runtime probe passed on both frozen builds: `/tmp/jx-next7k-probe.js`.
No Test262 sources or harness modified. No alternative source checkout. Agent-owned hunks preserved outside the runtime commit.
Release timing comparison not yet performed.

## Completed Wave 2 and buffer follow-up

Wave 2 completed all 22 suites: 50,713 executions, +2,181 newly passing, 5 newly failing (core generated RegExp cases), +2,176 net.

Buffer implementation commit: `f7c8f57`. Physical shared and concrete TypedArray prototypes, real ArrayBuffer/SharedArrayBuffer/DataView descriptors, immutable backing stores, integer-indexed property semantics, subclass initialization, corrected Atomics coercion and allocation-free scalar byte access. Agent-owned source edits were preserved.

Wave 5 frozen binary: `/mnt/temp/jx-next7k-checkpoint5-20261124` (SHA256 `1d82d592ad153e2acb93ff1933c47641d27ee7154510f7d54b8e506f9acd5046`). Build and focused buffer probes succeeded.

| Suite | Round baseline pass | Wave 2 pass | Wave 5 pass | Executions | Round gains | Round regressions |
|---|---:|---:|---:|---:|---:|---:|
| buffers | 4730 | 4888 | 5530 | 6884 | 800 | 0 |
| Date | 502 | 1176 | 1176 | 1220 | 674 | 0 |
| Uint8Array | 20 | 124 | 128 | 140 | 108 | 0 |

Wave 5 targeted total: 8,244 executions, +1,582 net, no newly failing cases. Four transient Wave 4 metadata regressions removed. Incremental gain vs Wave 2: +646. Latest per-suite evidence (Wave 2 with three Wave 5 results substituted, not one complete run of Wave 5): 44,308/50,713 passing, +2,827 gains, 5 regressions, +2,822 net; 4,178 net gains remain toward +7,000. Exact IDs in `/tmp/jx-next7k-wave5-stats.json`.

Wave 5 language gate: 943/1100 passing, +70 vs fixed gate baseline, 0 newly failing, all five kernel checksums match; VERDICT OK. Both Wave 2 language regressions repaired. Logs `/tmp/jx-next7k-wave5-regress.log` and `/tmp/jx-next7k-wave5-regress.txt`. Release timing and consolidated all-suite Wave 5 comparison remain outstanding. RegExp, VM and Intl agent changes remain separate and are not counted as unverified gains.
