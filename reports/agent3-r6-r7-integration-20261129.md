# Agent 3 — R6/R7 source-level and pinned-executable integration report
Date: 2026-11-29 UTC
Repository: /root/extraction/dataset/data/ky-jit/ir

## Scope and architecture
Owner: Agent 3. Mandatory specification reviewed: complete FINAL(2).md, BASELINE.md, pc_ssa.md, AGENTS.md and WORKTRACK.md. Keep exactly two paths: existing verified-register-bytecode JX-VM and verified native Metal. No new VM, AST evaluator, heap or GC. Shared semantic/runtime and object ownership remain under Agents 1 and 2.

Touched source files (all backed up, hash-guarded and checked):
- src/vm/continuation.rs: post-callback assumption validation, exact live-register indexes, checked transfer and explicit callback-result destination.
- src/vm/callback.rs: delegates to the single fail-closed callback assumption recheck authority.
- src/bin/jx.rs: removes three production AST fallback paths, uses VM before guest entry, denies post-native-trap replay, admits verified bytecode for native IR semantic trap markers.
- tests/agent3_cli_no_ast_fallback.rs: four new executable integration tests, seven VM recovery fixtures and trap/output test.
The patch did not edit Agent 1 / 2 source files or the Test262 scorer.

## Safety invariant and changes
Previously, native callback rechecks silently passed ShapeGuard, PrototypeGuard, ArrayKindGuard, StableBackingGuard, InBoundsGuard, CallTargetGuard and WorldVersionGuard with no expected-value evidence. A second copy of the unchecked logic existed in vm/callback.rs. This is unsound because a guest callback may invalidate an assumption before native code consumes it.

Now the two call sites use one fail-closed implementation: NonNullGuard is locally checked against valid in-range registers; all other unsupported guard classes deopt until real versions/shape/heap witnesses are supplied. EffectGuard fails closed without proof that the callback was effect-free. The new checked try_deopt_to_vm verifies after-instruction phase, lexical environment, register/slot indices, and unrepresentable pending exception state rather than silently dropping it. A new explicit result-destination API avoids overwriting register zero when the correct target is elsewhere. Native callback register indices are now u32, matching the JX bytecode Reg ABI (the previous u8 truncated register 300 to 44).

The production CLI previously silently invoked reference AST interpreter after native lowering decline, missing native function entry, and post-execution native traps. This was observed in 7/7 original hybrid examples. Both the callback-effects contract and FINAL(2).md §3 prohibit this path. It now uses existing verified bytecode before guest entry. After a native trap has executed observable guest operations, full-script replay on AST or VM is prohibited; completed output is emitted once and an explicit error is returned until a checked exact native continuation exists. Explicit --tier=reference-only retains the reference oracle. A conservative native SSA pre-entry gate detects the lowerer's exact compiler-generated ConstInt(1) + ConstInt(0) + I32Div fallback marker with matching value registers and routes such functions to VM. Dead markers cause conservative early fallback, never an effect replay; all other admitted native fast paths remain in place.

Input/output: source and requested execution tier -> verified VM bytecode execution or admitted compiled execution; no new semantic representation. Observable effects: already completed print/host callbacks not replayed after a trap. Memory/GC: no new object/heap representation; checked register map and lexical environments replace lossy frame reconstruction. No dependencies changed.

## Verified executable-level evidence
Frozen compiled production-tree candidate:
  /mnt/sharedata/worktrack/agent3-host-resolution-20261129/cli-ast-fallback-r7/jx-r7-ir-admission-candidate
SHA-256: 51161afc6240bb204a56c5fbeb8c9e7fa54a62295f094b60cf44bdc1cd58cfee
The unstripped build has a distinct hash, recorded in r7-ir-binary-hashes.txt. Snapshots of source and the exact benchmark/test artifact are separate. Concurrent repo changes prevent claiming a full immutable source revision for the integrated build; this binary is pinned and immutable.

Direct real-executable tier probes: 11/11 passed, including 7/7 formerly hybrid->AST examples now executing VM, two unchanged native fast-path cases, one const-assignment trap preserving earlier print exactly once, and explicit reference-only oracle availability. See cli-ast-fallback-r7/pinned-executable-tier-audit.json.
Rust real-executable CLI integration tests: 4/4 passed, exact Cargo log cli-ast-fallback-r7/cargo-cli-test.log.
Five published benchmark checksum correctness gates: 5/5, all still compiled tier and with exact unchanged results (fib 832040, mandelbrot 97350000, spectral 0, fannkuch -29539, nbody -5902). Exact results/durations in cli-ast-fallback-r7/five-kernel-gate.json. These are kernel correctness gates, NOT a throughput/speedup claim and timings under concurrent compilation are not stable performance benchmarks.

## Verified strict pinned VM-only Test262 scenarios
All run against the SAME pinned SHA-256 above, preserving original frozen source/baseline, no AST fallback, 8/8 execution-tier controls passed in each suite. No previously passing scenario was lost.
- Dynamic-import assignment-expression: 54 scenarios; passed 50; failed 0; unverified 4.
- Import attributes: 44 scenarios; passed 34; failed 4; unverified 6.
- Module-code: 1,197 scenarios; passed 690; failed 6; unverified 501.
These numbers are unchanged compared with pre-R6/R7 R5 for the same frozen cohorts, not 17 or 428 new passes. Total across these three disjoint frozen cohorts: 774 passes, 10 failures, 511 unverified of 1,295 scenarios (not the full Test262 corpus and not engine-wide compatibility). Prior supplemental async audit of 428 cases is NOT counted as pass and remains awaiting independent certification.
Evidence: cli-ast-fallback-r7/test262-{assignment,attributes,module}-after/, *strict-replay.log, round7-integration-manifest.json.

## Rust callback-continuation evidence
First fresh integrated Rust suite vm::continuation::tests: 18/18 passed after upstream compiler repair, including six newly added adversarial tests for 7 unwitnessed guard types, invalid/missing non-null registers, malformed state maps, pending thrown value, incorrect effect phase, register 300 index preservation and explicit result destination. Exact log continuation-fail-closed-r6/cargo-r6-after-upstream-fix.log.
vm::callback::tests was executed directly from the already-compiled, pinned Rust lib-test binary SHA-256 c58af55ecdb039feed7a04421abdfe527178b70e16226d4ee304ac15167b8f50. This unit-test executable includes all newly added continuation test symbols (confirmed via --list) and returned 5/5 passing callback tests. Combined continuation and callback unit tests are 23/23. Log: continuation-fail-closed-r6/pinned-callback-unit-test.log. The separate metal_continuation integration suite was queued behind other agents' Cargo builds and MUST be scored separately after completion. Initial run was blocked by upstream verify/escape.rs type errors, then another upstream opt/escape.rs test-only private-field mistake. Other owners repaired both; Agent 3 did not change their files. Latest remaining tests are queued in continuation-fail-closed-r6/cargo-rest-after-owner-fix.log.

## Remaining architectural dependencies / unsupported
- The legacy compatibility deopt_to_vm helper still exists; native owners must switch all live side-exits to the checked transfer and provide exact PC/version/resume phase, live root and machine-location reconciliation. The new checked transfer refuses before-operation transfers and unrepresentable exceptional states; it does not fabricate complete native continuation support.
- Native trap path is fail-closed instead of executing both tiers. Workloads with unhandled native traps can now explicitly fail pending true post-effect VM transfer. Conservative IR preadmission handles compiler-emitted unconditional semantic fallback markers only; dynamically failing runtime guards require precise continuation metadata and are not replayed.
- Source-phase ModuleSource host support (6 module-code failures) and JSON/text host module attributes (4 import-attributes failures) need canonical host/runtime integration by owners; Agent 3 has not fabricated these features.
- 4 assignment, 6 attributes, 501 module-code scenarios are unverified. Do not change trusted verifier or credit frontend parse-only results as VM execution. The full release corpus, native/VM compiler parity, async/generator stress and representative performance distributions remain outstanding.
- No heap/GC layout, builtin semantic authority, PC-SSA, JX-MSSA or SPP internals were replaced or modified by R6/R7. Further native admission lowering optimizations should follow independent strict benchmark gates.

## Complete evidence locations
- reports/agent3-precise-continuation-hardening-20261129.md
- reports/agent3-production-tier-no-ast-20261129.md
- /mnt/sharedata/worktrack/agent3-host-resolution-20261129/continuation-fail-closed-r6/
- /mnt/sharedata/worktrack/agent3-host-resolution-20261129/cli-ast-fallback-r7/
