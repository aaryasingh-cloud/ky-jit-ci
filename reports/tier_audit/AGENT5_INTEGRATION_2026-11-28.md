# Agent 5 integration checkpoint — 2026-11-28

## Evidence
- Frozen debug executable SHA-256: f14e46accb65e33096967be0ca16d9c015eeb0ba3be1ffc798e45da183e37ded.
- Corpus: /mnt/sharedata/worktrack/agent5-vm-sample-20261128-1749 (103352 scenarios discovered, 24 selected, 7 VM passes, 2 frontend passes, 15 failures, 0 unverified; not a compatibility estimate).
- Integration: /mnt/sharedata/worktrack/agent5-integration-20261128-1751 (9/10 checksum- and tier-gated smoke tests).
- Benchmark: /mnt/sharedata/worktrack/agent5-benchmark-20261128-1753 (120 invocations, 3 repeats per engine/workload; VM RegExp failed all 3).
- Existing strict replay controls: 8/8.
- Full corpus has not been run. Fresh integrated build not independently certified. Concurrent agent builds are active.
- Test/harness dependency hashes checked at discovery and completion; this detects changes but is not an isolated physical corpus snapshot. Module host linkage, raw witness and async-effect restrictions of trusted verifier remain.
- No edits to engine runtime or execution semantics. No files deleted.

## Handoff (observed symptoms; root causes not yet certified)
Agent 1: Object.getOwnPropertyDescriptor on RegExp BuiltinMethod rejected; coordinate callable representation with Agent 4.
Agent 2: Uint8Array(ArrayBuffer) refused; BigInt64Array non-array object refused; String.split and Set.isDisjointFrom dispatch failures. Coordinate buffer views with Agent 1.
Agent 3: module/prelude refusal, eval strict-variable test, async-generator completion and class async-generator test; investigate synthetic identifier U+FDD2 with Agent 4.
Agent 4: Temporal PlainDateTime/ZonedDateTime, Intl.Locale/DateTimeFormat, RegExp.test dispatch; coordinate U+FDD2 and callback handling with Agent 3.
All identities appear in results.jsonl; avoid adding recoveries across overlapping agents.

## Performance
Cold-process numerical median VM 64.871ms; reference 20.662ms; Node 39.528ms; Node JITless 46.338ms.
Three-run hardware-counter means: VM 527417136 instructions, 225444115 cycles, 429043 branch misses; reference 124654391 instructions, 54152161 cycles, 172123 branch misses.
VM instruction count ~4.23x reference; branch miss fraction 0.37% vs 0.86%. This is a debug-build measurement; no production performance admission decision.
100000-iteration profile checksum 4799685 verified; 135 samples captured, symbol resolution timed out. No specific hotspot yet certified.
Peak RSS and raw observations saved in benchmark results.json. QuickJS/Hermes and real libraries not benchmarked in this round. No speed optimization attempted before stable release profile.

## Release blockers
- Concurrent Agent 3 build logged E0425 missing ObjectRef in ops_async.rs; source subsequently changed to import/qualify ObjectRef, fresh build verification pending.
- VM CLI rejects module graph and separate Script prelude before entry.
- Reference namespace imports in VM are currently aliases to canonical runtime types, not alone evidence of AST execution. Audit actual execution edges and GC root contracts separately.
- GC relocation, bytecode serialization, native continuation tests not yet independently gated.
- FINAL.md not found in checked project directories; BASELINE.md, WORKTRACK.md and pc_ssa.md are at dataset root.
- Need stable source/build snapshot, optimized candidate, complete corpus run, integrated correctness and regression gates, real-library and steady-state benchmark suite. Production readiness NOT established.
