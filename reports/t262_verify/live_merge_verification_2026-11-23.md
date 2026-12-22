# JX-IR live main merge and verification — 2026-11-23

Verified: 2026-11-23 14:11 UTC. Working repository: /home/azureuser/dataset/data/ky-jit/ir. Branch: main.

## Source history and coordination

- Initial live Git checkpoint: 9045bc5.
- Integrate String.prototype metadata and BigInt exact-width/coercion fixes: c2eb449 (72 insertions and 8 deletions in reference/interpreter.rs).
- Portable N-body fixed-point truncation, preserving the -5902 checksum on JX and Node: 8545f15.
- Fix benchmark harness to enforce only equivalent-source checksums: e4dacc3.
- Ignore Python verification bytecode: e59bbbe.
- The seven supplied historical source candidates were compared file by file. The older full-file variants were not copied over newer live Temporal, VM and interpreter code. Only the two outstanding additive interpreter patches were integrated.
- Active agents retain disjoint ownership: interpreter/runtime, VM/lowering, and frontend/parser. Do not overwrite their edits with old candidate files.

## Build verification

- Main debug and optimized release builds succeeded from runtime-source commit c2eb449.
- Source SHA-256 aggregate before/after compilation: 8f53d769d94bfb545a61b9006deda45f45977a1c30144dd3462ee678a5fb3953 (unchanged).
- Frozen debug binary SHA-256: 3b155dbd4941465ec57e1c609397eff8d4bd6e591dc6697019ba5cae218bdbac.
- Frozen release binary SHA-256: 6828db5ffcdc6020bc7a921238c998a128bc63dbcad29cd59c5ba0b4d7a05055.

## Official Test262 verification

| Scope | Previous passed / executed | Main passed / executed | Newly passed | Regressed |
|---|---:|---:|---:|---:|
| built-ins/Temporal | 6,844 / 9,232 | 6,848 / 9,232 | 4 | 0 |
| intl402/Temporal | 3,112 / 4,080 | 3,112 / 4,080 | 0 | 0 |
| Combined Temporal | 9,956 / 13,312 | 9,960 / 13,312 | 4 | 0 |
| RegExp + String + Number + BigInt | 4,428 / 7,033 | 4,448 / 7,033 | 20 | 0 |

- Main 7K remaining failed executions: RegExp 1,195; String 1,058; Number 262; BigInt 70.
- The 20 newly passing 7K executions are 16 String.prototype metadata results and 4 BigInt.asIntN/asUintN results, default/strict pairs.
- Independent BigInt gate: 84/154 main versus 80/154 old, 4 gains, no regressions.
- Existing 1,100-case language regression gate: 930 PASS / 170 FAIL / 0 SKIP, 57 new passes, 0 newly failing, all five kernel checksums invariant; VERDICT OK.
- Release targeted smoke: eight Temporal+BigInt executions passed with no failures.

## Official repository performance benchmark

Method: bench/run.py whole-process, 15 measured repetitions per kernel, Node running identical bench/jx ports with a print shim, with prior and current optimized release binaries.

| Kernel | Previous JX median ms | New JX median ms | Delta (new/old) | Node port median ms | JX/Node checksum |
|---|---:|---:|---:|---:|---|
| fib | 13.11 | 13.01 | -0.76% | 47.01 | 832040 = 832040 |
| mandelbrot | 312.33 | 310.10 | -0.71% | 338.94 | 97350000 = 97350000 |
| spectral | 11.90 | 12.10 | +1.68% | 40.65 | 0 = 0 |
| fannkuch | 35.36 | 34.37 | -2.80% | 43.64 | -29539 = -29539 |
| nbody | 26.31 | 25.60 | -2.70% | 41.86 | -5902 = -5902 |

- Both benchmark runs returned PASSED — all equivalent-source checksums match.
- The original V8 fannkuch/nbody/spectral programs are different workloads; only identical JX/Node ports are valid for the primary ratio.
- Bench fixture nbody.js now makes all 8 truncating divisions explicit using ToInt32 (| 0). Both Node and JX produce -5902.
- Measured whole-process medians fluctuate under concurrent jobs; these five kernels have no substantial median slowdown in this benchmark, but this does not prove all runtime performance gates.
- Optimized binary size: 6,798,032 bytes old vs 10,221,800 bytes new (+50.36%); attribution to a single patch is not possible because the prior binary predates other live changes.

## Next high-impact failure families (do not overlap agents)

- RegExp: prototype 489 failures (Symbol.replace 117, unicodeSets 66, Symbol.split 62, Symbol.match 50); property escapes 348; owner interpreter/runtime.
- String: prototype 943 failures (split 200, replaceAll 74, replace 47, matchAll 44); overlaps RegExp well-known-symbol delegation, so coordinate the shared protocol fix between interpreter/runtime and VM teams.
- Number: prototype 152 failures (toString 88); owner interpreter/runtime.
- BigInt: 70 failures, including prototype 30 and asIntN/asUintN 28 combined; owner interpreter/runtime.
- Do not turn a large Test262 category into arbitrary 50-test patches: fix one shared observable semantics path, run the category, compare exact failure IDs, then run the Temporal and kernel regression gates.

## Evidence on the VPS

- /tmp/jx-main-temporal-20261123-run.log and /tmp/jx-main-temporal-20261123-stats.json
- /tmp/jx-main-7000-20261123-run.log and /tmp/jx-main-7000-20261123-stats.json
- /tmp/jx-live-7000-verified-stats.json (pre-merge baseline)
- /tmp/jx-main-bigint-gate-20261123.log
- /tmp/jx-main-regression-20261123-run-v2.log
- /tmp/jx-main-release-20261123-run.log
- /tmp/jx-official-bench-20261123-prev.log and /tmp/jx-official-bench-20261123-current.log
- /tmp/jx-official-bench-20261123-summary.json

These results verify the frozen binary built from commit c2eb449. Subsequent Git commits in this report update benchmark fixtures, benchmark validation and documentation, not the JX engine runtime code.
