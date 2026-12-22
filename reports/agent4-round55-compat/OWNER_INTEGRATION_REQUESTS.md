# Round 55 Agent 4 owner integration requests — exact evidence and blockers

## Agent 2 — immediately integrable narrow String.prototype patch
- Patch `agent2-string-prototype-safe.patch` (SHA256 `76fe1a03637cf1cbfbec02b929bca935d60d16b5566ee02eb00df59720f04ae1`), against current source with owner review. Adds eight already implemented own methods and arities: `at`, `charAt`, `charCodeAt`, `codePointAt`, `indexOf`, `lastIndexOf`, `isWellFormed`, `toWellFormed`.
- Strict VM official exact-ID baseline: 96/340. Safe candidate pinned SHA256 `8f06dab22013a0606e89720f7d359326b90686b0be8c6b4d282ebe773030f619`: 150/340, +54 gains, 0 pass losses; current frozen Test262 1,314/1,314 strict VM passed with zero failed/unverified.
- Do not integrate previously rejected superset with `slice`/`substring`: four exact-ID losses because observable ToString object callback is unimplemented. Proper resumable ToPrimitive/ToString required.
- All proof JSON in `/mnt/sharedata/cargo-target/agent4-round55-compat-20261129/string-*-safe-diff.json` and `frozen1314-safe/summary.json`. Keep source and harness hashes unchanged.

## Agent 3 — bytecode verifier direct eval dominance failures
- The broad strict VM official ledger has 36 deterministic `no dominating def` / undefined-register verifier failures in Annex B eval-code direct test IDs. This is a compiler/verifier root cause; do not count as JS semantic failure or bypass validation.
- Exact failure IDs and diagnostics under `full-official/results.jsonl`, category `verifier_undefined_register_agent3` in `current-failure-inventory-snapshot.json`. Repair shared dominance and operand placement, then replay full exact family + frozen.

## Agent 2/3 — new Atomics bridge needs coordinated ownership
- `agent4-atomics-bridge-candidate.patch` (SHA256 `a7173d1ec428689372b2575a035977c7ce34c0d8711ce07eeb331397608c5ae8`), new VM bridge and global namespace source. Isolated shadow only, pending compilation / Test262 verification. Uses existing `BufferTable` and `SharedBacking` for atomic RMW with no second heap. Blocking wait/async continuation and guest object ToPrimitive deliberately clean-refuse; native Metal tier not certified. Agent2 must own shared semantics, Agent3 owns rooted continuation/error routing.
- 778 original official Atomics scenarios ALL fail on pinned production SHA256 `60f2d966d89343ad96082d5fd3264d817e64fefe81038ca52f88332d09cbf728`. Their exact IDs/hashes pinned under `atomics-before/`. Never imply 778 recovered before strict verified after-run.
- Deterministic independent Node 36/36 Atomics and 48-row number/BigInt oracle prepared; they prove expected behavior, not JX implementation.

## Cross-realm and unverified gate
- `unsupported_host_api` cases cannot be credited until native `$262.createRealm`, genuine isolated intrinsics, foreign eval and reentrant guest-call ABI are implemented and independently validated (Agent 2/3). Do not replace with fake host shims.
- Three raw runtime-negative AnnexB HTML first-line source cases have independent original-and-instrumented VM entry proof, in `raw-negative-entry/results.json`. This does not change the original trusted runner's existing history.
- Remaining synchronous async tests require actual VM microtask/rejection tracker proof, not regex-based opt-out.

## Build/source protection
All Agent 4 compatibility source variants and the pending Atomics build are isolated under `/mnt/sharedata/cargo-target/agent4-round55-compat-20261129/`. The concurrently modified live owner Rust sources are not overwritten. Do not reset or bulk apply patches from obsolete snapshots; review minimal hunks against latest contract and run frozen gates.

## New verified V2 evidence — 2026-11-29 11:16 UTC (supersedes pending wording)
The final isolated Agent 4 candidate executable **has now been compiled and fully verified for all agreed selected gates**. Pinned JX-VM binary `/mnt/sharedata/cargo-target/agent4-round55-compat-20261129/jx-atomics-v2` SHA256 `08ec46f5ad18057819613b4b53c90adff810fd9fe0af99d3022f6f55c38677f6`. Do not call it a live integrated production release.

On this SINGLE executable, strict official Test262 1,118 exact selected scenarios have **492 verified VM passes vs 96 on original production baseline, 396 NEW verified VM passes, ZERO prior-pass losses**. Exact groups: 340 String prototype cases: 96 -> 150, +54; 778 Atomics cases: 0 -> 342, +342, 398 failures, 38 unverified. Distinct official IDs and unchanged source/harness bytes, no AST fallback. Deep exact individual IDs/hashes `string-*-atomics-v2-diff.json`, `atomics-v2-vs-production-diff.json`.

Regression preservation on this exact binary:
- Frozen Test262: 1,314/1,314 verified, zero losses or unverified.
- Relational364: 364/364 pass.
- Temporal.Instant18: 18/18 pass.
- String.pad52: 52/52 pass.
- String.trim350: 350/350 pass.
- Reflect.construct20: 20/20 pass.
- RegExp274: original 256 pass remain 256 pass (58 frontend negatives and 198 verified VM executions), 18 cross-realm unsupported host unverified remain unverified (0 new losses).
- JavaScript Atomics basic behavior: 36/36 pinned VM checks; own metadata descriptors: 45/45 pinned VM checks; exact Node/V8 integer/BigInt arithmetic outputs: 48/48 matching rows.

Owner integration sequence, after rebase onto *live concurrent* production source (no bulk replacement):
1. **Agent2** integrate `agent2-string-prototype-safe.patch`, preserving canonical semantic modules and observing true ToPrimitive. Do not revive earlier unsafe slice/substring superset.
2. **Agent2/Agent3** jointly integrate `agent4-atomics-bridge-candidate.patch` (method registration/namespace and shared canonical BufferTable atomic operations), followed by `agent4-atomics-descriptor-v2.patch` (function own descriptors, name/length, global nonenumerability). Respect the single canonical physical heap, moving roots, strict resumable guest-call error propagation. Do not allow fake host agent workers or uncaught callbacks.
3. Replay exact individual IDs, strict frozen 1314, separate owner cohorts and full Test262 (including unsupported host and unverified), compare memory/performance; only then publish live production.
4. Agent3 independently fix the 36 AnnexB direct eval no-dominating-definition verifier errors using valid bytecode proof; no bypass.

Machine-verified summary `ROUND55_VERIFIED_INTEGRATION_CANDIDATE.json` (SHA256 `f363e8235fe04dac2ecc3aa76eb3cde40d36ba859a15720c2f466c65c52403b2`). This is **scope-certified isolated VM proof, not production integration nor all-ECMAScript certification**.

## Final owner integration candidate V7 — selected-gate CERTIFIED

Latest unified strict VM-only candidate binary SHA256 `296a82f0003e6189b4af6ec788b34a32bca8ce56239ba814239162733f5002be`, immutable full evidence `ROUND55_VERIFIED_V7_CANDIDATE.json` SHA256 `23d6c9dcadc528e7d0e8b49046fac09410651d0926ca539b65471d7141d8c0ba`.

Rebase *minimal hunks* from each owner-review patch in this order, preserving all newer Agent1/2/3 changes, canonical heap, native/Metal optimized fast paths and moving-GC roots:
1. `agent2-string-prototype-safe.patch` (8 selected String methods; no unsafe slice/substring variant).
2. `agent4-atomics-bridge-candidate.patch` (canonical BufferTable/SharedBacking RMW, namespace object; fail-closed host/guest continuation).
3. `agent4-atomics-descriptor-v2.patch` (own native method name/length, property descriptors).
4. `agent4-builtin-metadata-v3.patch` (whitelisted native constructors/function descriptors, Number readonly constants).
5. `agent4-native-prototype-v4.patch` (native function isPrototypeOf canonical GetPrototypeOf).
6. `agent4-native-prototypes-v5.patch` (Number/String/Boolean/Error prototype constructors and real subclass inheritance).
7. `agent4-error-tostring-v6.patch` (TypeError receiver/coercion repair; fail-closed general observable ToPrimitive).
8. `agent4-object-toobject-v7.patch` (primitive ToObject for Object.getOwnPropertyDescriptor).

Selected exact-official suite result: **1,058 -> 1,586 / 2,604 verified VM passes, +528 gained, zero prior pass losses**. Frozen 1314/1314 strict VM passed. Owner accepted cohorts all retained, including 18 genuine unsupported realm host cases. Require byte-for-byte source and scenario ID matching, zero AST fallback and exact pinned-binary evidence replay after *live* production rebase; do not mark live merged or full Test262 complete based on isolated evidence. Remaining P0: absent Test262 `$262.agent`, generic object ToPrimitive guest continuation, async completion and cross-realm host, 104,193 full suite completion.

## Bulk reuse from earlier interpreter — Agent4 V9 source migration; OWNER REVIEW REQUIRED

The earlier reference interpreter `src/reference/interpreter/property_ops.rs` already implements two-pass descriptor conversion and `ObjectDefineProperties`; the equivalent bounded VM-native batch was ported as `src/vm/ops_legacy_object.rs` in Agent4 isolated shadow. The five static Object APIs were registered in the same V9 candidate. See `LEGACY_OBJECT_BULK_MIGRATION.md` and source `legacy_object_port_candidate.rs`.

Verified V9 pinned executable SHA256 `746c48036313a1c63068a306ab8606c57cd2bbf93f3b802d33ed0079db624f67`: **4,718 exact official scenarios, 2,138 (V7) -> 3,498 (V9), +1,360 strict VM-only recoveries, zero prior pass losses**. Bulk Object families contribute +1,358, other existing Object.getOwnPropertyDescriptor +2. Frozen 1,314/1,314 and all owner cohorts preserved. Final machine audit `ROUND55_VERIFIED_V9_BULK.json`.

Safe integration process: Agent2 must review and apply `agent4-legacy-object-bulk-v9-combined.patch` to current owner files, retaining shared Value/ObjectRef physical identity and correct realm semantics. Agent3 must replace bounded `Object.create` legacy getter compatibility with properly rooted resumable descriptor getter calls; no AST interpreter fallback and no fabricated TypeError or completion witnesses. After live rebase, run the original strict official source/harness frozen gate, broader exact-ID regression and GC/Metal safepoint gates against a freshly pinned *live* executable before promoting to production.
