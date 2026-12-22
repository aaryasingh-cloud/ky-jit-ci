# Agent 4 — Round 55 continuing recovery (2026-11-29 UTC)

## Strict official Test262 verified integration candidate V4 (do not equate to live production)

Pinned executable `/mnt/sharedata/cargo-target/agent4-round55-compat-20261129/jx-native-prototype-v4`, SHA256 `238434d2f5ea523c3628575471fa1d28f4af20f2696f68c947bb548e45996fbe`.

Exactly 2,418 distinct official Test262 scenarios, matching immutable original Test262 source/harness/compiled input hashes:

- Atomics 778: 0 -> **342 verified VM passes**, 398 fail, 38 unverified; +342, no prior pass loss.
- Eight String.prototype families 340: 96 -> **150 verified VM passes**, +54, no prior pass loss.
- Number 680: 466 -> **530 verified VM passes**, +64, 148 fail, 2 unsupported cross-realm unverified, no prior pass loss.
- Object.getOwnPropertyDescriptor 620: 444 -> **464 verified VM passes**, +20, 156 fail, no prior pass loss.
- Total selected **1,006 -> 1,486 verified strict-VM passes**, **+480**, **ZERO prior pass losses**, no AST fallback.

Additional `Object.prototype.isPrototypeOf` official family: 10/20 retained, 0 new; independent Node-vs-JX native prototype probe 21/21 passes. Independent native metadata/Number intrinsic property behavior probes 124/124 passes. Promise large family replay 1,458 scenarios showed **576 verified before -> 576 verified after**, zero gains/losses; 42 earlier failures became unverified due insufficient async completion evidence, uncredited. V4 frozen regression gate **1,314/1,314**, all previous passes retained. All Agent 2 accepted owner cohorts retained: relational 364/364, Temporal.Instant 18/18, padding52/52, trim350/350, Reflect20/20, RegExp274: 256 pass+18 unsupported host unverified unchanged. Official 104,193 scenario broad campaign on separate earlier executable is still incomplete.

Owner review patch chain, not merged into live owner source: `agent2-string-prototype-safe.patch`, `agent4-atomics-bridge-candidate.patch`, `agent4-atomics-descriptor-v2.patch`, `agent4-builtin-metadata-v3.patch`, `agent4-native-prototype-v4.patch`.

## V5 — experimental prototype correctness (NOT APPROVED due 8 losses)

Pinned candidate SHA256 `ce416a621e50ae58145cf5ca68e9b2e01dd2c6a50ef8d0361814084ed93b17db`, source `/mnt/sharedata/cargo-target/agent4-round55-compat-20261129/builtin-protos-shadow-v5`, patch `agent4-native-prototypes-v5.patch` SHA256 `06582d3493783067b812f589652eb804b2547b464f86e58314d909b853e9e7fa`.

- Number 680: 466 -> 536 (+70, no losses).
- Object.getOwnPropertyDescriptor 620: 444 -> 486 (+42, no losses).
- Error 186: 52 -> 54 (+10 gained, but **8 prior pass losses** in `Error.prototype.toString` tests) — therefore V5 is **REJECTED as regression-free** regardless of frozen 1,314/1,314 being intact.
- JS prototype-layout Node/JX probe 52/52 passes. The 8 Error losses are concrete receiver TypeError classification and `ToString(message)` Symbol/missing-callable coercion defects; should NOT hide in harness.

## V6 and V7 — new isolated owner-safe corrections pending verification

V6 source `/mnt/sharedata/cargo-target/agent4-round55-compat-20261129/error-tostring-shadow-v6`, patch `agent4-error-tostring-v6.patch` SHA256 `51448575d9a37bc03512ede9823e163e05d26a19ad3ad2c8c877c406723c0f03`:
- Error.toString invalid receiver error is a TypeError.
- Symbol name/message conversion raises TypeError.
- Object with both `toString` and `valueOf` uncallable throws TypeError; generic observable guest ToPrimitive callback remains a clearly unverified continuation refusal, NOT an incorrectly labeled TypeError/pass.
- Uses canonical VM property lookup and existing error string metadata, no competing object store; legacy errors may remain until callbacks implemented.

V7 source `/mnt/sharedata/cargo-target/agent4-round55-compat-20261129/object-primitive-shadow-v7`, patch `agent4-object-toobject-v7.patch` SHA256 `6f191d834245618c4ba9337d926d32f76f210add6036f9cbf2ebb5036a090e5f`:
- Object.getOwnPropertyDescriptor performs ES ToObject on non-null primitives; retain String exotic own properties and return undefined for missing Number/Boolean/Symbol own keys; keep null/undefined error and unsupported exotic-function behavior fail-closed.
- Node oracle `object_toobject_v7_probe.js` 10/10; V5 VM fails first case, proving missing feature.

**Do not count V6/V7 gains until compiled pinned binaries, exact official family replay and frozen+owner regression gate.** Both source snapshots are isolated. Other agents' concurrently edited live `src/vm` files MUST NOT be replaced wholesale.

## Final V7 selected-scope certification — 2026-11-29 ~12:00 UTC

Pinned isolated JX VM `/mnt/sharedata/cargo-target/agent4-round55-compat-20261129/jx-object-primitive-v7`, SHA256 `296a82f0003e6189b4af6ec788b34a32bca8ce56239ba814239162733f5002be`. All selected comparisons replay original, unmodified, official Test262 input files/harness with strict VM-only entry/completion and *exact identical IDs* across before/after, no fallback and no previous pass losses:

| Family (distinct scenario IDs) | Original verified | V7 verified | New gains | Still failed/unverified |
| --- | ---: | ---: | ---: | --- |
| Atomics 778 | 0 | 342 | +342 | 398 failed / 38 unverified |
| String prototype 340 | 96 | 150 | +54 | 190 failed |
| Number 680 | 466 | 536 | +70 | 142 failed / 2 unverified |
| Object.getOwnPropertyDescriptor 620 | 444 | 496 | +52 | 124 failed |
| Error 186 | 52 | 62 | +10 | 118 failed / 6 unverified |
| **TOTAL 2,604** | **1,058** | **1,586** | **+528** | **0 prior pass losses** |

Strict frozen Test262 **1,314/1,314 pass, 0 fail, 0 unverified**. Agent2 previously accepted owner cohorts preserved: relational364/364, Temporal.Instant18/18, pad52/52, trim350/350, Reflect20/20, selected RegExp274 remains 256 pass, 18 unsupported cross-realm host unverified, zero prior-pass losses. VM-only behavior probes: 52/52 native constructor prototypes, 124/124 native function metadata/immutable Number constants with supported `delete`, 21/21 prototype chain, 36/36 Atomics arithmetic, 45/45 Atomics property descriptors, 10/10 primitive ToObject. Supplementary three Annex-B raw negative entry witnesses proven independently but *not included* in 528 engine semantic gains.

V5's 8 prior-pass losses in Error were **repaired** in V6 and preserved by V7: Error 52 -> 62 gains10 with *zero* losses. The V7 ToObject change directly recovered 10 more Object.getOwnPropertyDescriptor Test262 scenarios than V6 (V6 486 -> V7 496), with zero regressions. V7 patch `agent4-object-toobject-v7.patch` SHA256 `6f191d834245618c4ba9337d926d32f76f210add6036f9cbf2ebb5036a090e5f`.

Machine-verified evidence report `ROUND55_VERIFIED_V7_CANDIDATE.json` SHA256 `23d6c9dcadc528e7d0e8b49046fac09410651d0926ca539b65471d7141d8c0ba`, with immutable binary hash, official exact-ID comparisons and independent probes. **This is an isolated candidate, NOT yet integrated into concurrent live production.** The full original 104,193-scenario campaign is still in progress on a different, older binary; its partial total is NOT the new candidate's global ECMAScript percentage. No native Metal / AST fallback / real cross-realm / multi-agent workers / async continuation certification is implied.
