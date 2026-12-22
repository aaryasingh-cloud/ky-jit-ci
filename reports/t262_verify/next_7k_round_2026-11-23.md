# JX-IR 7K next-compatibility round — verified 2026-11-23

## Scope and owner isolation

Main Git source: /home/azureuser/dataset/data/ky-jit/ir (same inode as /home/kumarr/extraction/dataset/data/ky-jit/ir).
Engine changes: commit ea9d0bf, in src/frontend/lexer.rs and src/reference/interpreter.rs only.
Concurrent OpenCode VM/realm changes in other files are NOT included in the frozen binary nor this commit and were not staged.

## Library selection and implementation

- Kept already-installed corvus-regex-ecma262 0.2.7 for early RegExp literal syntax validation instead of downloading regress.
- Kept temporal_rs 0.2.6, num-bigint 0.4.8, ryu-js 1.0.4 and unicode-normalization 0.1.26; no unverified dependency was introduced.
- Lexer: validate literal flags and RegExp pattern grammar early, so negative: parse tests throw SyntaxError before evaluation. Dynamic RegExp construction remains runtime-based.
- String.replaceAll: spec GetSubstitution $$, $&, $-prefix and $-suffix; callback argument/position handling, empty-needle matching, preserve plain-literal source.replace() fast path.
- An experimental runtime RegExp routing change was evaluated but reverted before commit due zero gains in its targeted groups. Engine source contains no such runtime change.

## Official Test262 RegExp + String + Number + BigInt (7,033 executions)

| Family | Baseline passed | Verified passed | Verified failed |
|---|---:|---:|---:|
| RegExp | 2,561 | 2,945 | 811 |
| String | 1,385 | 1,409 | 1,034 |
| Number | 418 | 418 | 262 |
| BigInt | 84 | 84 | 70 |
| **Total** | **4,448** | **4,856** | **2,177** |

- Exact failure-ID comparison: 408 newly passing, 0 newly failing, of 7033 runs.
- New passes by family: {'RegExp': 384, 'String': 24}.
- SHA256 frozen debug binary: b52a265390898b62648b83aabd9ce41b9bd1e9d24e6e16a27b89555b2cdd721d.
- The first high-concurrency sweep (8 threads, 6s/test) produced 24 false new timeouts in huge generated Unicode-property cases; each was reproduced successfully using the SAME 6s timeout at 2 threads, 28/28 passes in 14 files.
- Above final 4-thread sweep is authoritative for this report; it is not the uncorrected earlier 8-thread output.

## Independent regression gates

- Full built-ins/Temporal: 6,848/9,232; full intl402/Temporal: 3,112/4,080.
- Combined Temporal: 9,960/13,312, newly failing 0, binary hash unchanged during run.
- Language 1,100-case gate: 930 PASS, 170 FAIL, 0 SKIP; 0 newly failing versus stored baseline. VERDICT OK.
- Fixed numeric checksums: fib=832040; mandelbrot=97350000; spectral=0; fannkuch=-29539; nbody=-5902.

## Performance gate — alternating release binaries (15 paired runs each)

| Kernel | Old release median (ms) | New release median (ms) | New/old median |
|---|---:|---:|---:|
| fib | 13.203 | 13.230 | 1.0020x |
| mandelbrot | 308.844 | 309.009 | 1.0005x |
| spectral | 12.590 | 12.645 | 1.0044x |
| fannkuch | 35.474 | 34.164 | 0.9631x |
| nbody | 27.108 | 26.912 | 0.9928x |

- Both official 15-run bench/run.py --node-ports sweeps returned PASSED with identical JX vs Node-port output checksums; sequential timing was noisy under VPS load. Interleaved old/new is used above for regression decisions.
- Old optimized executable: 10,221,800 bytes; new: 10,230,480 bytes; difference +0.085%.
- New optimized release SHA256: c8e35c1ea4b9137a97a9232e54acce8ae0d61d1782b690af5dbb3fd6c20852b2.
- Five numeric kernels show no material median timing regression (see individual rows). Do not extrapolate to all RegExp or Unicode parsing workloads.

## Remaining targets (from the verified 7K failure IDs)

- RegExp: 811 failed executions; highest leaf groups: RegExp/prototype/Symbol.replace: 117, RegExp/prototype/Symbol.split: 62, RegExp/prototype/Symbol.match: 50, RegExp/prototype/exec: 40, RegExp/prototype/Symbol.matchAll: 34
- String: 1,034 failed executions; highest leaf groups: String/prototype/split: 200, String/prototype/replaceAll: 50, String/prototype/replace: 47, String/prototype/matchAll: 44, String/prototype/match: 36
- Number: 262 failed executions; highest leaf groups: Number/prototype/toString: 88, Number/prototype/toPrecision: 16, Number/prototype/toExponential: 14, Number/prototype/toFixed: 14, Number/prototype/valueOf: 10
- BigInt: 70 failed executions; highest leaf groups: BigInt/prototype/toString: 12, BigInt/prototype/valueOf: 10, BigInt/asIntN/arithmetic.js: 2, BigInt/asIntN/asIntN.js: 2, BigInt/asIntN/bigint-tobigint-toprimitive.js: 2

Focus upcoming changes on observable RegExp well-known-symbol methods (@@split, @@replace, @@match, @@search) and String.prototype.split delegation, then Number radix and BigInt coercion. Keep native fast paths and reject incorrect shortcuts.

## Evidence paths on VPS

- /tmp/jx-verified-7000-4threads-20261123.run.log
- /tmp/jx-verified-7000-4threads-20261123-stats.json
- /tmp/jx-main-7000-20261123-stats.json
- /tmp/jx-regex-timeouts-replay-6s-20261123.run.log
- /tmp/jx-final-temporal-20261123.run.log
- /tmp/jx-final-temporal-20261123-stats.json
- /tmp/jx-final-regression-20261123.run.log
- /tmp/jx-round2-interleaved-bench-20261123.run.log
- /tmp/jx-round2-interleaved-bench-20261123.json
- /tmp/jx-20261123-next-release-build.run.log
