# Agent 2 — Round 56 Production Semantic Reconciliation

**Status:** Production snapshot compiled; all required selected **strict JX-VM-only Test262 gates pass** on one pinned production executable. All 43/43 Rust integration tests have now executed and passed on the exact pinned source, including 4/4 new native-physical-realm tests. No AST fallback or reference compile shims.

## Production source and executable

- Immutable source snapshot: `/mnt/sharedata/cargo-target/agent2-round56/reconciled/snapshot`.
- Source manifest: `/mnt/sharedata/cargo-target/agent2-round56/reconciled/ROUND56_PRODUCTION_SOURCE_MANIFEST.json`; **887 hashed source/build-input files**.
- Pinned production executable: `/mnt/sharedata/cargo-target/agent2-round56/reconciled/jx-production-pinned`.
- **Executable SHA-256:** `9f8116fefc4b73627f73352b7f86fb00f3c6873c2d5fd423dfbd2214331e78ce`.
- Reproducible build: `cargo build --offline --locked --no-default-features --bin jx -j 2`, exit 0, no source compile workarounds. Compiler warnings exist but no E0277 threading errors remain in the snapshot.
- Machine evidence: `/mnt/sharedata/cargo-target/agent2-round56/reconciled/ROUND56_RECONCILED_EVIDENCE.json`.
- First integrated candidate, used as independent pre-fix control: SHA `6ea55c66356fb6f4993dd85aea8b5b86d794b3676a70e3e9c611531163f485ac`. Even before the final foreign-realm callable fix, that physical-object candidate independently passed 1,314/1,314 frozen, 364/364 relational, and 274/274 RegExp.

## Owner-safe source reconciliation

Agent 2's eleven accepted Round 55 semantic/realm source files were verified byte-identical with `reports/agent2-round55-source-sha256.json` before this round. The source snapshot preserves:

1. **Agent 1:** `src/runtime/value.rs` and `src/gc/generational.rs` ordinary-object native GcHeap physical allocation, write-barrier, root and collection work; changes from Agent 1 landed between two Round 56 snapshots and were retained, not reverted. The native heap physical owner uses the accepted explicit exclusive Send wrapper, not our own unsafe threading workaround.
2. **Agent 3:** VM V2 receiver, continuation and native-root bridge; `src/vm/native_root_bridge.rs` was newly present in the reconciled snapshot. Agent 2 did not overwrite these files.
3. **Agent 2:** `src/vm/realms.rs`, `src/vm/semantic_property.rs`, canonical Error, RegExp, Temporal, ordinary property/accessor handling from the accepted Round 55 candidate, plus targeted Round 56 repair.
4. **Agent 4:** only `reports/agent4-round55-compat/agent2-string-prototype-safe.patch` applied to `src/vm/ops_classes.rs` and `src/vm/ops_objects.rs`; the rejected larger `slice`/`substring` patch was **not** applied.

**Round 56 semantic repair:** Foreign native `RegExp.prototype.source` accessor existed with a tagged home-realm function but had been treated as noncallable because the generic `builtin_fn_name()` rejected names beginning with `«`. Both `builtin_fn_name()` and `builtin_fn_length()` now unwrap a *recognized* `«realm:N»` tag only for their function metadata/callability calculation. The function VALUE keeps its tag for correct home-realm dispatch. Canonical `Get`, `Reflect.get`, Proxy and descriptor paths all reuse the fix; no duplicate algorithm in the GC. Exact owner-safe patch: `reports/agent2-round56-realm-native-callable.patch` (SHA-256 `50eeb67c878f429f916b12ef28c112ae6beb517ff3b152427b49e2632eb232a2`). Before: foreign prototype `.source` and `Reflect.get` returned `undefined`; after: both `(?:)`; composite cross-realm Proxy probe returned `true` with strict VM-tier markers.

## Pinned executable selected strict Test262 results

All runs use the **same** final executable above. Every official scenario is original and hashed; tier controls enforce JX-VM-only and no fallback. The real realm Test262 host passes through to JX's native `$262.createRealm`, rather than the unchanged *legacy* JS harness's unsupported stub.

| Original selected Test262 cohort | Pass | Fail | Unverified |
|---|---:|---:|---:|
| Frozen integrated regression | **1,314** | 0 | 0 |
| Relational | **364** | 0 | 0 |
| Temporal.Instant | **18** | 0 | 0 |
| String padding | **52** | 0 | 0 |
| String trimming | **350** | 0 | 0 |
| Reflect.construct | **20** | 0 | 0 |
| RegExp getter/toString original scenarios, JX-native realm host | **274** | 0 | 0 |

Evidence: `reconciled/gate-frozen1314`, `gate-relational364`, `gate-temporal18`, `gate-pad52`, `gate-trim350`, `gate-reflect20`, `gate-regexp274-real-host`, and `ROUND56_VERIFICATION_SUMMARY.json`. Cross-realm RegExp **18/18** are included within RegExp 274, not additional official coverage. The baseline cohort counts overlap and must not be presented as a full-corpus pass rate.

The Agent 4 narrow String gate on the final executable: **340 original scenarios, 150 pass, 190 fail, zero unverified; 96 old passing cases retained, exactly 54 verified new passing cases, zero losses**. Logs `reconciled/gate-string340`; independent pre/post transition proof `ROUND56_STRING340_SUMMARY.json`. `slice`/`substring` excluded.

Node/V8 differentials on the same binary: 26/26 relational values/error types/callback-effect ordering; 2,048/2,048 exact UTF-16 output arrays from a newly generated 1,024×2 padding corpus, including lone surrogate code units. Evidence: `ROUND56_RELATIONAL_DIFFERENTIAL.json` and `ROUND56_UTF16_2048_DIFFERENTIAL.json`, with input/source hashes and full stdout.

## Native/semantic integration and the remaining work

**Verified:** clean production-source build; ordinary-object native GcHeap physical allocation and VM semantic operations coexist; exact selected strict VM Test262 gates are green; foreign home-realm native RegExp getters and independent intrinsics work with direct/Reflect/Proxy guest operations. Agent 2's four-case Rust integration test `tests/agent2_round56_physical_realm.rs` passed 4/4 and checks native getter metadata, cross-realm Proxy trap order, wrong-receiver foreign TypeError identity, and physically owned ordinary global roots after VM moving GC. Actual Cargo test result: 4 passed, 0 failed; test binary and source hashes are recorded in `ROUND56_RUST43_EVIDENCE.json`.

**Not yet proven / explicit dependencies:**

- Genuine `foreignRealm.evalScript` remains deliberately fail-closed; full first-class foreign guest function `[[Realm]]`, foreign guest closure activation, and nested native guest-call `BuiltinOutcome::Pushed` need Agent 3 continuation and frame realm transport. Do not substitute AST execution or duplicate VM instances.
- Agent 1/Metal native safepoint/root ABI and physical payload integration across *every* exotic/native internal slot remain separately owned; these green selected VM tests do not certify Metal native-to-VM transfer or a full finished universal GcHeap migration.
- Unmodified legacy Test262 host still reports its original 18 realm scenarios unsupported; 274/274 and 18/18 credited above use the explicitly recorded native JX Test262 host bridge and original sources/harness hashes.
- Accepted Round 55 Rust tests **39/39**, plus new Round 56 native/realm tests **4/4**, passed against the same 887-file immutable production source. Separate Cargo test runner logs and 12 test-executable hashes are recorded in `ROUND56_RUST43_EVIDENCE.json`.
- The checkout is actively receiving concurrent Agent 3 and optimizer changes. This certificate applies **only to the exact immutable 887-file source manifest and executable SHA above**. Any later changed live source requires a newly pinned and replayed build. No full 104,193-scenario Test262 compatibility rate is claimed.

Production source and provenance are recorded via pinned manifest and owner-safe changes, not by replacing entire files with older snapshots.

### Supplemental canonical physical-object probes

On the same pinned final binary, three additional strict VM-only scripts each printed `true`, exited 0, and emitted exactly one enter/complete VM tier marker:

- `js-canonical-physical-property.js`: physically backed ordinary `Object.create` object with `OrdinaryGet`, `OrdinarySet`, own descriptors, `Reflect.defineProperty`, `Delete`, `Has`, prototype accessor receiver and side effects, observable `ToPropertyKey` coercion order, Proxy get/set/has trap order, and `Reflect.construct` with custom `newTarget` prototype.
- `js-stress-crossrealm-physical.js`: 12,000 ordinary allocations, two foreign globals, realm-specific native constructors, and preserved stored object identities.
- `js-crossrealm-constructors.js`: independent realm globals, RegExp prototypes, Error constructor inheritance, `new` and cross-realm `instanceof` checks.

Evidence: `/mnt/sharedata/cargo-target/agent2-round56/reconciled/ROUND56_CANONICAL_PROPERTY_STRESS_PROBES.json`. The exact guest-language snippets in three of the four new Rust cases were independently run as strict VM JS and passed 3/3: `/mnt/sharedata/cargo-target/agent2-round56/reconciled/ROUND56_NEW_RUST_JS_SMOKES.json`. These are supplemental black-box tests, not substitutes for the linked native GC compaction test.

## Round 56 integrated Rust test certificate

The clean `cargo test --offline --locked --no-default-features` suite runs completed successfully against the immutable 887-source-file reconciled production tree, with no AST/reference fallback and no compile workarounds. **43/43 tests passed, zero failed, across 12 Rust test suites**: 24 retained Round 54 tests, 12 realm tests + 3 semantic-property tests from Round 55, and 4 new Round 56 tests. The four new tests include physically migrated ordinary `GcHeap` owner count and live global root re-acquisition after semantic moving GC.

Log files: `/mnt/sharedata/cargo-target/agent2-round56/reconciled/round56-rust-integration.log` and `round56-rust-accepted24.log`. Each of the 12 executed test binaries has its SHA-256 recorded in `ROUND56_RUST43_EVIDENCE.json`, together with test-source SHA-256. This is linked Rust integration evidence for the pinned source, not proof that arbitrary future concurrent checkout changes pass.
