# Clean 5k compatibility round — 2026-11-24

Verified live-main development checkpoint: `f07b6e1` (integration `8a55733`, Array.from/search fix `9a6e279`). Frozen executables were built from the live tree; agents continued development separately in the same working tree, so this report certifies the binary hashes below, not subsequent working-tree edits. No test or harness changes were made for this round.

**Result: +5,179 net passes; 5,231 gains, 52 regressions, 22,966/28,799 passing.**

| Suite | Baseline pass | Verified pass | Executions | Gains | Regressions | Net |
|---|---:|---:|---:|---:|---:|---:|
| intl-temporal | 3112 | 3676 | 4080 | 568 | 4 | +564 |
| temporal | 6848 | 8592 | 9232 | 1772 | 28 | +1744 |
| intl | 0 | 652 | 1570 | 652 | 0 | +652 |
| buffers | 2429 | 4278 | 6884 | 1863 | 14 | +1849 |
| core | 5398 | 5768 | 7033 | 376 | 6 | +370 |
| Total | 17787 | 22966 | 28799 | 5231 | 52 | +5179 |

Baselines are the previously saved, non-overlapping suite results, not a single uniform baseline executable. All final new-side official Test262 results use the same frozen debug binary. Comparisons are by exact failed test ID (path and mode); counts exclude replay duplicates. The initial core run had 5685 passes and 1348 failures, including 83 timeouts. Replayed all 44 affected files (88 executions) using two workers, the same six-second timeout and unchanged binary: 88 passes, 0 failures. Only original timeout failures were removed. The corrected core result is 5768/7033. Before replay the aggregate was +5096 net, with 135 regressions.

## Regression gate

Fixed 1100-test regression list: 941 pass, 159 fail, 0 skip; zero newly failing cases against its saved baseline, zero kernel mismatches. This is distinct from the official suite comparison, which retains 52 regressions. Buffer regressions are seven detached-buffer search cases in both modes; native transfer smoke checks pass, but the official host failures remain counted.

## Release timings

15 alternating old/new whole-process runs after three warm-ups per executable/kernel; first run unrestricted, repeat pinned to CPU 3. Both runs validate all five expected outputs. Positive change denotes slower execution. These are shared-server timing samples, not isolation guarantees.

| Kernel | Old median ms (first) | New median ms (first) | Change | Old median ms (pinned) | New median ms (pinned) | Change |
|---|---:|---:|---:|---:|---:|---:|
| fib | 13.373 | 14.610 | +9.25% | 15.160 | 15.750 | +3.89% |
| mandelbrot | 307.079 | 309.298 | +0.72% | 311.687 | 314.052 | +0.76% |
| spectral | 12.841 | 13.421 | +4.52% | 14.832 | 14.425 | -2.74% |
| fannkuch | 33.934 | 36.282 | +6.92% | 34.848 | 35.864 | +2.92% |
| nbody | 27.317 | 26.971 | -1.27% | 26.536 | 27.151 | +2.32% |

Unrestricted geometric-mean median runtime change: +3.96%.

Pinned geometric-mean median runtime change: +1.40%.

## Evidence

- Debug: `/mnt/temp/jx-clean5k-batch2-20261124`, SHA256 `3c029c053cb948910c9f292b91a0115c94918748f0b25d4b433f496bcf21f512`.
- Old release: `/mnt/temp/jx-round3-release-39cb680-20261123`, SHA256 `c7ea22a6a9dc33e7fc5ab5ddfc9261d3898ec8a1f14b2107367ea5a4d92d2b74`.
- New release: `/mnt/temp/jx-clean5k-release-20261124`, SHA256 `17abd95fbab459920cc0634c33238155a51bd28dd8231d9fa9972fda26ea6d32`.
- Baseline logs: `/tmp/jx-round3-mainfinal-7000-20261123.log`, `/tmp/jx-main-builtins-temporal-20261123.log`, `/tmp/jx-main-intl402-temporal-20261123.log`, `/tmp/jx-next5k-extra-buffers-old.log`, `/tmp/jx-next5k-extra-intl-old.log`.
- New logs: `/tmp/jx-clean5k-final-{core,temporal,intl-temporal,buffers,intl}.log`; raw and reconciled JSON: `/tmp/jx-clean5k-final-stats.json`, `/tmp/jx-clean5k-reconciled-stats.json`; replay: `/tmp/jx-clean5k-timeout-replay-0.log`.
- Gate: `/tmp/jx-clean5k-regression.log`; timing data: `/tmp/jx-clean5k-benchmark.json`, `/tmp/jx-clean5k-benchmark-pinned.json`.

## Remaining regressions (exact IDs)

### intl-temporal

- `intl402/Temporal/Duration/prototype/toLocaleString/taint-duration-prototype.js` (default)
- `intl402/Temporal/Duration/prototype/toLocaleString/taint-duration-prototype.js` (strict mode)
- `intl402/Temporal/ZonedDateTime/prototype/toLocaleString/time-zone-canonicalized.js` (default)
- `intl402/Temporal/ZonedDateTime/prototype/toLocaleString/time-zone-canonicalized.js` (strict mode)

### temporal

- `built-ins/Temporal/Duration/from/argument-non-string.js` (default)
- `built-ins/Temporal/Duration/from/argument-non-string.js` (strict mode)
- `built-ins/Temporal/Duration/prototype/toLocaleString/return-string.js` (default)
- `built-ins/Temporal/Duration/prototype/toLocaleString/return-string.js` (strict mode)
- `built-ins/Temporal/Instant/prototype/toLocaleString/return-string.js` (default)
- `built-ins/Temporal/Instant/prototype/toLocaleString/return-string.js` (strict mode)
- `built-ins/Temporal/PlainDate/prototype/toLocaleString/return-string.js` (default)
- `built-ins/Temporal/PlainDate/prototype/toLocaleString/return-string.js` (strict mode)
- `built-ins/Temporal/PlainDate/prototype/toPlainDateTime/argument-wrong-type.js` (default)
- `built-ins/Temporal/PlainDate/prototype/toPlainDateTime/argument-wrong-type.js` (strict mode)
- `built-ins/Temporal/PlainDate/prototype/toZonedDateTime/argument-wrong-type.js` (default)
- `built-ins/Temporal/PlainDate/prototype/toZonedDateTime/argument-wrong-type.js` (strict mode)
- `built-ins/Temporal/PlainDateTime/prototype/add/throws-if-duration-days-too-large.js` (default)
- `built-ins/Temporal/PlainDateTime/prototype/add/throws-if-duration-days-too-large.js` (strict mode)
- `built-ins/Temporal/PlainDateTime/prototype/toLocaleString/return-string.js` (default)
- `built-ins/Temporal/PlainDateTime/prototype/toLocaleString/return-string.js` (strict mode)
- `built-ins/Temporal/PlainDateTime/prototype/withPlainTime/argument-wrong-type.js` (default)
- `built-ins/Temporal/PlainDateTime/prototype/withPlainTime/argument-wrong-type.js` (strict mode)
- `built-ins/Temporal/PlainMonthDay/prototype/toLocaleString/return-string.js` (default)
- `built-ins/Temporal/PlainMonthDay/prototype/toLocaleString/return-string.js` (strict mode)
- `built-ins/Temporal/PlainTime/prototype/toLocaleString/return-string.js` (default)
- `built-ins/Temporal/PlainTime/prototype/toLocaleString/return-string.js` (strict mode)
- `built-ins/Temporal/PlainYearMonth/prototype/toLocaleString/return-string.js` (default)
- `built-ins/Temporal/PlainYearMonth/prototype/toLocaleString/return-string.js` (strict mode)
- `built-ins/Temporal/ZonedDateTime/prototype/toLocaleString/return-string.js` (default)
- `built-ins/Temporal/ZonedDateTime/prototype/toLocaleString/return-string.js` (strict mode)
- `built-ins/Temporal/ZonedDateTime/prototype/withPlainTime/argument-wrong-type.js` (default)
- `built-ins/Temporal/ZonedDateTime/prototype/withPlainTime/argument-wrong-type.js` (strict mode)

### buffers

- `built-ins/TypedArray/prototype/includes/BigInt/detached-buffer-during-fromIndex-returns-false-for-zero.js` (default)
- `built-ins/TypedArray/prototype/includes/BigInt/detached-buffer-during-fromIndex-returns-false-for-zero.js` (strict mode)
- `built-ins/TypedArray/prototype/indexOf/BigInt/detached-buffer-during-fromIndex-returns-minus-one-for-undefined.js` (default)
- `built-ins/TypedArray/prototype/indexOf/BigInt/detached-buffer-during-fromIndex-returns-minus-one-for-undefined.js` (strict mode)
- `built-ins/TypedArray/prototype/indexOf/BigInt/detached-buffer-during-fromIndex-returns-minus-one-for-zero.js` (default)
- `built-ins/TypedArray/prototype/indexOf/BigInt/detached-buffer-during-fromIndex-returns-minus-one-for-zero.js` (strict mode)
- `built-ins/TypedArray/prototype/indexOf/detached-buffer-during-fromIndex-returns-minus-one-for-undefined.js` (default)
- `built-ins/TypedArray/prototype/indexOf/detached-buffer-during-fromIndex-returns-minus-one-for-undefined.js` (strict mode)
- `built-ins/TypedArray/prototype/lastIndexOf/BigInt/detached-buffer-during-fromIndex-returns-minus-one-for-undefined.js` (default)
- `built-ins/TypedArray/prototype/lastIndexOf/BigInt/detached-buffer-during-fromIndex-returns-minus-one-for-undefined.js` (strict mode)
- `built-ins/TypedArray/prototype/lastIndexOf/BigInt/detached-buffer-during-fromIndex-returns-minus-one-for-zero.js` (default)
- `built-ins/TypedArray/prototype/lastIndexOf/BigInt/detached-buffer-during-fromIndex-returns-minus-one-for-zero.js` (strict mode)
- `built-ins/TypedArray/prototype/lastIndexOf/detached-buffer-during-fromIndex-returns-minus-one-for-undefined.js` (default)
- `built-ins/TypedArray/prototype/lastIndexOf/detached-buffer-during-fromIndex-returns-minus-one-for-undefined.js` (strict mode)

### core

- `built-ins/RegExp/call_with_regexp_match_falsy.js` (default)
- `built-ins/RegExp/call_with_regexp_match_falsy.js` (strict mode)
- `built-ins/RegExp/call_with_regexp_not_same_constructor.js` (default)
- `built-ins/RegExp/call_with_regexp_not_same_constructor.js` (strict mode)
- `built-ins/String/prototype/S15.5.4_A2.js` (default)
- `built-ins/String/prototype/S15.5.4_A2.js` (strict mode)

