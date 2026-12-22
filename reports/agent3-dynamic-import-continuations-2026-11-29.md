# Agent 3 — VM dynamic-import execution and evidence (2026-11-29)

Scope: extend the existing register-bytecode JX-VM and shared runtime; no new VM, no AST execution fallback, no changes to the trusted Test262 acceptance rules.

## Integrated verified build

- Frozen, stripped executable: /mnt/sharedata/worktrack/agent3-host-resolution-20261129/specifier-continuations-r2/jx-specifier-continuations-verified
- Binary SHA256: 3b6fdea2795e84b7a5e8fcb96ae1ce116804e083780cfe97c52aa580235ec568
- Four fresh targeted suites: 40/40; specifier ToPrimitive 12/12 (independent Node.js references 12/12), attribute-value getters 6/6, options getters 9/9, dynamic import args 13/13.

## Strict pinned Test262 replay

| Frozen suite | Pass | Fail | Unverified | Transition |
|---|---:|---:|---:|---|
| Dynamic-import attributes / 44 | 30 | 8 | 6 | 24 pass→pass; 6 fail→pass; 8 fail→fail; 6 unverified→unverified |
| Dynamic-import assignment / 54 | 48 | 4 | 2 | 37 pass→pass; 11 fail→pass; 4 fail→fail; 2 unverified→unverified |
| Module-code / 1,197 | 690 | 6 | 501 | Zero changes, zero losses |

All eight execution-tier controls passed per replay; parse negatives remain frontend evidence rather than VM-execution credit. No score was claimed for unverified scenarios.

## Verified implementation families

- Import attributes: guest getters, abrupt completion identity, continuation reentrancy and GC-rooted values; empty-string accessor own-key enumeration fixed.
- Object import specifiers: @@toPrimitive hint String, toString, valueOf fallback, observable getter method lookup, method receiver identity, rejection Promise completion, evaluation ordering, reentrant import cache.
- Entire regression suite uses the pre-existing VM bytecode verifier, without AST fallback.

## Remaining failure clusters

- Module-code: 6 failed source-phase ModuleSource object/namespace scenarios, local host representation unavailable.
- Import attributes: 6 Proxy ownKeys/getOwnPropertyDescriptor scenarios, 2 text module host-support scenarios.
- Assignment expression: 2 tagged-template construction/lowering scenarios, 2 unary-negation primitive coercion scenarios (a separate fix in r3 is pending full compilation and strict replay).

## Unverified scenarios (do not count as passes)

- Module-code: 424 apparent async-effect synchronous files lack VM quiescence/rejection evidence; 77 negative module-phase files are quarantined by trusted verifier design.
- Independent sidecar inventory agent3-unverified-module-phase-audit.json records 73 observed phase/type markers and 4 constructor-only marker cases. All 77 remain officially unverified pending Agent 5 independent certification; no verifier thresholds were relaxed.

## Evidence

- Immutable prior frozen binary and original ledgers: attribute-continuations-r1/, module-getter-after/, assignment-getter-after/.
- Current run ledgers and manifests: specifier-continuations-r2/test262-{attributes,assignment,module}-after/.
- Node.js version and all 12 reference outputs: specifier-continuations-r2/node-reference/result.json.
- Before/after source snapshots: attribute-continuations-r1/ and specifier-continuations-r2/*.pre.
- Round 3 unary primitive conversion: src/vm/helpers.rs and tests/agent3_unary_primitive_coercion.rs (not part of the r2 pinned binary).

## Next production integration details

- **Tagged templates**: the parser emits a synthetic call whose callee is TEMPLATE_SITE_SENTINEL and arguments are site id, cooked string array, and raw string array (frontend/parser.rs parse_template_site). The semantic-to-bytecode lowerer currently treats this internal marker as an ordinary unresolved identifier, causing the 2 assignment-expression failures. Correct repair must implement GetTemplateObject caching per site/realm, frozen cooked/raw arrays, undefined cooked values for invalid tagged escapes, ordered substitution evaluation, and VM-verifiable execution; do not lower to a fresh non-frozen array on every invocation.
- **Import attributes Proxy**: before loading, execute Proxy ownKeys, getOwnPropertyDescriptor, and enumerable-value Get callbacks in observable order through the existing Reflect/VM continuation mechanism. Preserve revoked-proxy and non-configurable target invariants, ignore symbol keys and non-enumerable keys, and reject thrown original guest values through the import promise. No no-op bypass.
- **Source-phase ModuleSource**: coordinate with the canonical module/object owner before introducing an AbstractModuleSource representation. The current host explicitly rejects source-phase binding rather than faking a namespace binding.
- **Unverified**: Agent 5 must establish independent native phase and promise-quiescence evidence before promoting any of the 501 module-code quarantined cases; never change official flags, fixture bytes or benchmark scoring thresholds to force a pass.

## Round 3: unary primitive coercion (verified)

- Pinned binary: /mnt/sharedata/worktrack/agent3-host-resolution-20261129/unary-primitive-r3/jx-unary-coercion-verified; SHA256 bdc6cb143c02c61b100b33493a096eadb43446fbab49b1f68e18b107a70b704c.
- Five targeted suites: 44/44 passes, including four Node-matched primitive unary-minus regressions.
- Strict replay on this exact binary: assignment expressions 48 pass, 2 fail, 4 unverified; import attributes 30 pass, 8 fail, 6 unverified; module code 690 pass, 6 fail, 501 unverified. All eight tier controls passed in each run; zero previously passed scenarios lost.
- Two unary-expression scenarios moved fail→unverified, **not** fail→pass: the runtime exception was repaired but sync tests with asynchronous effects still require independent quiescence evidence. No verifier changes.

## Round 4: Proxy import attributes (strict VM replay verified)

- Frozen production-compiled candidate: /mnt/sharedata/worktrack/agent3-host-resolution-20261129/proxy-attributes-r4/early-concurrent-compiled-probe, binary SHA256 `989c0662ee1471f76869bcfaa3802319f7970476ad5037baf11daecc757232a9`. This was built from the concurrent production tree by an existing Cargo build, independently copied and frozen; complete whole-repo source provenance is not claimed.
- Existing shared `Object.keys`/`Reflect.get`/Proxy ownKeys + descriptor continuations now process import attributes, preserving key order, getter callbacks, GC roots and abrupt guest throw identity as a Promise rejection. No separate VM, no AST fallback.
- 9/9 new independently referenced Node.js 22.23.5 cases passed on the pinned binary, versus 0/9 on the previous round's VM. The nine include callback throws, enumeration filtering, attribute value types, order, revocation and reentrant module identity.
- Strict 44-case import-attributes Test262 replay: **34 passed, 4 failed, 6 unverified**; from the pre-Proxy 30 passed / 8 failed / 6 unverified. The four new verified passes are two modes each of `2nd-param-with-enumeration-abrupt.js` and `2nd-param-with-enumeration.js`. No previous pass lost; all 8 tier controls passed. Remaining 4 fails are JSON / text host module-type support.
- Strict 54-case dynamic-import assignment suite: 48 pass / 2 fail / 4 unverified, zero losses; remaining tagged-template lowering 2 fails and unary expression async quiescence 2 additional unverified.
- Strict 1,197-case module-code suite: 690 pass / 6 fail / 501 unverified, zero losses.
- Manifest (binary hash, checked source snapshots, ledgers) at `/mnt/sharedata/worktrack/agent3-host-resolution-20261129/proxy-attributes-r4/candidate-manifest.json`; strict replay outputs `test262-{attributes,assignment,module}-early/`. Targeted standalone Rust `cargo test` using the shared build target is separately queued and should not be mislabeled complete before it finishes.

## Round 5 — tagged-template object migration and native async audit

- **Production changes:** `src/lower/semantic_to_bytecode.rs` lowers parser-owned `U+FDD3` template-site syntax to verified bytecode `GetEnv`/`Call`; `src/vm/ops_calls.rs` exposes compiler-owned `«template.GetObject»`; `src/vm/ops_async.rs` uses existing canonical heap and property integrity operations for frozen cooked/raw arrays; `src/vm/interpreter.rs` retains realm-local template identity through existing generational/moving-GC roots and relocation hooks. No separate VM, AST fallback or native shortcut.
- **Verified frozen compiled binary:** `/mnt/sharedata/worktrack/agent3-host-resolution-20261129/template-site-r5/post-change-concurrent-probe`, SHA256 `489f11b5639a62c9224af2c3c0863d99b884f681f7bc06705f7ff1300d9c9f5c`. Eight independent Node.js 22.23.5 reference cases matched; the previous pinned r4 VM failed all eight with the internal template-site ReferenceError; the new frozen VM passed all eight with exactly one VM-tier enter and completion each. Source snapshots and baseline evidence are preserved.
- **Strict frozen Test262 assignment-expression suite (54): 50 pass / 0 fail / 4 unverified**. Compared with original 37 pass / 15 fail / 2 unverified: 37 pass→pass, 13 fail→pass, 2 fail→unverified, 2 unverified→unverified. Newly verified tagged-template import default and strict scenarios.
- **Strict frozen import-attributes (44): 34 pass / 4 fail / 6 unverified**. No regressions relative to previous r4; four failures require JSON/text host module-type support, not the Proxy callback repair.
- **Strict frozen module-code (1,197): 690 pass / 6 fail / 501 unverified**. Zero changes/losses; six failures depend on actual source-phase `%AbstractModuleSource%` host support.
- All three strict replay suites pass eight tier-evidence controls and source-input immutability checks. No baseline/scorer/fixture modifications or unverified-to-pass promotions.
- Full evidence and manifest: `/mnt/sharedata/worktrack/agent3-host-resolution-20261129/template-site-r5/candidate-manifest.json`, `test262-{assignment,attributes,module}-after/`, `node-reference/result.json`, `node-reference/post-change-concurrent-probe.json`, `*.pre`. Source fingerprints are a checkpoint under concurrency, not a claim of whole-repo build provenance.

### Native asynchronous quiescence evidence (supplemental; not scored)

- On the **same frozen binary**, `JX_VM_AUDIT_ASYNC=1` replayed all **428** scenarios quarantined as `sync_test_async_effects_not_certified`, once with original source and once with a completion witness. Both runs preserved the source SHA/compiled SHA and exactly one VM-tier enter/completion. All 428 had identical native audit counters on both runs and zero runnable jobs, pending reactions, active jobs, active frames or parked root awaits.
- 426 of the 428 reported **zero unhandled rejections**; the two `unary-expr.js` default/strict scenarios reported **eight unhandled rejections each**, consistent with their source deliberately starting eight unobserved imports. It is **not** evidence of eight unexpected errors.
- Six independent positive/negative native-audit controls passed: an unhandled rejection counted as 1, a caught rejection 0, eight unhandled rejections counted as 8, resolved chains and microtask `then` chains drained with zero remaining jobs, and plain scripts quiesced. The host global `queueMicrotask` itself is not implemented and was excluded from controls; no false capability was claimed.
- Supplemental evidence is under `template-site-r5/native-async-audit/`, including `all-428-supplemental-summary.json`, each scenario's JSONL, and `async-audit-native-controls-v2.json`. The official Test262 **remains 428 unverified** in these categories until Agent 5 independently certifies asynchronous effects, completion protocol, and rejection semantics. The audit does not alter the trusted verifier and must not be used alone to inflate compatibility.

### Next dependencies

- Agent 2 / host integration: implement actual `AbstractModuleSource`/source-phase module binding identity, plus correct `$262.AbstractModuleSource` host capability; never replace with the module namespace or a fabricated constructor.
- Host integration for JSON/text module attributes: preserve synthetic module default-export semantics, canonical cache/identity, supported attribute rejection and evaluation order.
- Agent 5 verification: independently review the 77 module-negative phase candidates (73 with matching marker/type, 4 showing Test262Error constructor marker), and the new native async-audit evidence for 428 quarantined scenarios. Preserve official scoring until a vetted, independent native completion witness exists.
- Agent 3 standalone Rust 61-case seven-suite job started after R5 code changes; queued behind other agents' shared Cargo build lock at this report update. Keep exact job output separate from frozen-binary evidence until it finishes.

### Moving-GC template cache regression (verified)

- Added `vm::interpreter::agent3_template_site_gc_tests::template_cooked_and_raw_are_traced_and_remapped_through_compaction` to the existing VM unit tests, without a new GC or heap. It creates 3,000 unrooted predecessors, freezes and caches a cooked/raw tagged-template object, calls the existing moving collector, requires actual compaction and identity relocation, then verifies the cooked element, frozen raw element, and cached site identity are still correct.
- Fresh `cargo test --offline --no-default-features --lib agent3_template_site_gc_tests -- --test-threads=1` on the shared target finished **exit 0; 1/1 passed**. Exact compile/test output: `/mnt/sharedata/worktrack/agent3-host-resolution-20261129/template-site-r5/template-gc-test.log`.
- The test-only change to `src/vm/interpreter.rs` followed the frozen executable snapshot and is **not** claimed to be part of binary SHA256 `489f11...c9f5c`. The source tree stays concurrently edited by other agents. This test is a non-production-code regression assertion.
- **Overall confirmed R5 result:** seven standalone VM integration suites 61/61 and moving-GC unit test 1/1, strict Test262 assignment 50/0/4, attributes 34/4/6 and module-code 690/6/501; native async supplemental audit 428/428 quiescent with 426 zero unhandled and two expected eight unhandled. Unverified scores remain unchanged.
