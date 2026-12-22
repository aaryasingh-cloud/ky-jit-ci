# Independent Agent 1 Round 55 verification — NOT accepted
Generated UTC: 2026-11-29T10:57:02.451238+00:00

## Production and source integrity
- Live `src/runtime/value.rs` SHA-256 `526ee79dc2c21f2b5e94d3543188ad8d3bae011a9bc25e9a65dce1ff12a46998`. We did not edit Agent2/3/Metal production sources.
- Round54 VM executable SHA-256 `f7480a12848868f934d9fddae8dcefd92429b562287553904f64d3d4e739dd04`.
- Round55 pinned VM executable SHA-256 `682f2dc5b4eeee296385ff1f95754129222e9a18975be1b0253240a6b9374029`.

## Strict VM-only Test262 blocker
Pinned Round55: 850/1314 pass, 464 fail, **462 previously passing scenarios lost**.
Failed families: {'test/built-ins/Temporal/Instant': 408, 'test/built-ins/Temporal/Now': 48, 'test/built-ins/RegExp/prototype': 8}.
The 5 independent targeted ordinary-object VM probes all passed. This does NOT prove the broad failures are unrelated to physical migration; the physical-off A/B compiler build is pending, and no repair attribution is certified.

## New 500k ordinary-identity benchmark (4 alternating cold-process runs)
Median Round54: 3.435 s, 41198.0 KB RSS.
Median Round55: 3.865 s, 82596.0 KB RSS.
Round55/54 wall ratio: 1.125 (about 12.5% slower), RSS ~2x. This is not the prior exact benchmark script, and the shared VPS is contended. No parity claim.

## Production gate
BLOCKED. Ordinary physical record migration is present; arrays, environments, buffers, typed arrays, native internal slots and all Metal compiled native-to-VM safety remain unproven. No native/VM object handle reinterpretation is permitted. Files `perf.json`, `INDEPENDENT_GATE.json`, `bench.py` and `probes/*.stdout` preserve independent evidence.

## Attribution and code-owner safety
A separate frozen control/candidate comparison under `round55-physical-vm-ordinary/semantic-failure-isolation/constructor-isolation.json` has six old=42/current=-1 probes for Error/TypeError/SyntaxError constructor, Temporal/RegExp `assert.throws`, and Error.toString. This explains a major source of the 462 Test262 losses and is attributed to Agent2 Error-prototype semantics, not proven by the physical VM storage unit tests. Agent2 has live repairs pending source-pinned replay.

I halted my private physical-allocation-off A/B build because it was blocked on the shared Cargo target lock while multiple agents were compiling, and the targeted semantic differential already supplies a concrete culprit. Private test source is isolated under `/mnt/sharedata/worktrack/agent1-r55-physical-toggle-control-20261129`; no production source was replaced.

A preliminary Metal-only probe on the **VM-only executable** reported `LLVM Metal backend disabled at build time`, so it cannot count as an actual native integration test. The separate native-enabled executable was not yet pinned. No native compiled success is credited.
