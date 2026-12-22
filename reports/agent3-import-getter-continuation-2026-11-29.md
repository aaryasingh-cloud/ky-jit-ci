# Agent 3 — Resumable ImportCall options getter (implementation in progress)

## Objective
Extend existing JX-VM callback continuations to implement observable ImportCall options property access through the verified guest-call ABI. Preserve the ordinary-data-property fast path and shared module scheduler. This is not complete ECMAScript support.

## Source changes
- `src/vm/interpreter.rs`: `module_dispatch_import` selects the guest-getter lane; `RetPromise::ImportOptionsGetter { owner, spec }` records the continuation; `module_cached_import_after_with` resumes existing attribute validation and cached module resolution exactly once; `pop_return` delivers the resulting Promise to the original import call site, and `unwind` rejects on guest throws.
- `src/vm/ops_async.rs`: routes `ModuleInternal.import` to the new dispatcher, and explicitly guards against processing this continuation with the general Promise reaction handler. A one-line borrow-preserving Temporal receiver clone fixes an unrelated compile blocker introduced in the evolving production tree.
- `src/vm/frame.rs`: explicitly classifies the new continuation as holding only identity/string fields (no heap references) for GC root tracking.
- `tests/agent3_import_getter_continuations.rs`: nine Node.js-referenced cases, including getter result, throw identity, invalid options type, `this`, inherited getter, reentrant import cache identity, and null-prototype attribute object.
- `tests/agent3_dynamic_import_arguments.rs`: replaces old deliberate getter-refusal safety check with observable getter-executes-once assertion; separate attribute-value getter refusal remains guarded.

## Before evidence
- Pinned baseline binary SHA256: `042c7a1a675de5300b3a9cc35842d89f8e38b3a2b8e1030beceffba36eeb82a5`.
- All 9 new tests FAILED on baseline with unsupported synchronous accessor-dispatch refusal.
- Every test's expected output independently matched Node.js v22.23.5 (JSON stored as `node-getter-reference-9.json`).
- Baseline source snapshots `pre-guest-import-options-{interpreter.rs,ops_async.rs,frame.rs}` and source hashes retained under the worktrack.
- Repomix: `repomix-guest-getter-context.md` (6 files, 41,069 tokens), clean local security scan.
- New implementation compile/test: **COMPLETE**. Fresh Cargo and strict verified bytecode replays are included below.

## Verified integrated outcome

- Frozen integrated binary: `/mnt/sharedata/worktrack/agent3-host-resolution-20261129/jx-guest-getter-integrated`, SHA256 `0d1e048b12aaf729ce8bdb0566f4021ce604a118134ee420a523980f3f6fda3d`.
- Fresh Cargo **9/9 getter-continuation tests passed**, all nine independently verified against Node.js output. Frozen pinned-binary repeat also **9/9**. Before: **0/9**.
- Previous VM regression suites on the exact pinned binary: **89/89 passes**, including the rewritten positive getter-executes-once test. Combined current targeted suite total **98/98**.
- Strict VM Test262 import-attributes suite (44 scenarios) improved **22 pass / 16 fail / 6 unverified** to **24 pass / 14 fail / 6 unverified**. Exactly 22 pass→pass, 2 fail→pass, 14 fail→fail, 6 unverified→unverified. New passes: default and strict of `2nd-param-get-with-error.js` (thrown getter identity).
- Strict VM Test262 dynamic-import assignment suite (54 scenarios) stayed **37 pass / 15 fail / 2 unverified**; zero losses.
- Full strict VM 1,197 module-code scenarios stayed **690 pass / 6 fail / 501 unverified**. Exactly 690 pass→pass, 6 fail→fail, 501 unverified→unverified. Zero losses; original source hashes and compiled test hashes unchanged.
- All three suites passed eight execution-tier evidence controls. No fallback, silent skip, relaxed harness or assertion waiver.
- Explicit remaining gaps: import-attribute value getters; Proxy traps/ownKeys; guest object ToPrimitive for specifier; source-phase `AbstractModuleSource` objects; text modules; and 501 officially unverified module-code cases. No full ECMAScript/JX-Metal certification.
- Evidence: `getter-frozen-tests.log`, `node-getter-reference-9.json`, `import-attributes-getter-after`, `import-attributes-getter-transitions.json`, `assignment-getter-after`, `assignment-getter-transitions.json`, `module-getter-after` with `exact-transition-audit.json`.

