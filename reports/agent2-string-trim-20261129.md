# Agent 2 — Shared String Trim migration (2026-11-29)

Status: **258 uniquely recovered strict/default Test262 scenarios verified, zero matched losses** on a frozen integrated JX-VM binary. An additional object-callback continuation repair is in source and awaiting a new integrated build and strict replay; do NOT count its pending recoveries.

## Exact VM-only evidence
- Source: unchanged Test262 test/built-ins/String/prototype/{trim,trimStart,trimEnd}, 350 scenarios.
- Trusted verifier: reports/t262_verify/trusted_verify.py and reports/tier_audit/strict_vm_test262_replay.py, with eight tier-evidence controls passed. Agent2 exact-ID wrapper: reports/agent2_string_trim_campaign.py. Matched source SHA and harness SHA, strict/default, completed assertions and VM-tier witness required.
- Prior binary SHA: 51092391c637241616d0b94de6f3451bae9dff5eda3de271157c2f7e24fba5c5. Before: 4/350 pass.
- Frozen integrated binary: /mnt/sharedata/cargo-target/agent2-agent4-production-20261129/round-temporal-static-write/retry-1/jx; SHA: 3d2d45b03e7cb57ff7e668a051dac3f8afe1a7b2e1eaac0240d7ae1f07f586d9.
- After: 262/350 pass, 88 fail, zero unverified; **258 gains, zero losses**, exact matrix: /mnt/sharedata/cargo-target/agent2-agent4-production-20261129/string-trim-evidence/trim-matched-diff.json.
- Remaining 88 all report "string argument object coercion requires continuation" (trim 36, trimStart 26, trimEnd 26); not all can be credited by mere primitive trim implementation.
- Frozen Temporal exact-ID gate on same integrated binary: 1,296/1,314 pass, 18 fail, zero unverified, unchanged prior-pass baseline. Evidence round-temporal-static-write/retry-1/strict-1314.

## Pure algorithm and independent differential verification
- Canonical runtime/string.rs exact ECMAScript WhiteSpace/LineTerminator (25 UTF-16 code units), trim_units_range; reference interpreter and existing VM use the same helper. Lone-surrogate code units preserved. Three isolated tests passed, plus 65,536/65,536 code-unit matches against Node 22 V8 classification, no mismatches. Audit files string-trim-candidate.rs, rust-whitespace.txt, node-whitespace.txt.
- VM materialized own trim/trimStart/trimEnd methods and trimLeft/trimRight shared identity aliases; native function name/length descriptors, configurable prototype methods; dynamic this. Dedicated VM trim probe passed.
- No AST fallback; all production modifications extend existing JX-VM and existing canonical shared runtime.

## Object receiver callback repair IN SOURCE — verification PENDING
- New ReflectContinuation::StringTrim {leading,trailing} in src/vm/ops_async.rs: invokes existing TemplateToString verified guest-call continuation when receiver is an object; recursively handles @@toPrimitive, toString, valueOf, getter/Proxy callbacks, exception completions; primitive hot path unchanged.
- GC tracing/remapping explicitly visits no receiver for StringTrim because conversion's existing Key continuation and guest-call frames root values; StringTrim state contains only flags.
- New probe: probes/string-trim-object-conversion.js; Rust test: tests/agent2_string_trim.rs.
- Production binary and exact same 350 + 1,314 strict replays queued under string-trim-evidence/object-callback. Until results are complete, maintain 262/350 as verified score.

## Ongoing separate work
- The 18 frozen Temporal.Instant failures depend on Agent3 class/super/newTarget and relational ToPrimitive guest ABI; do not alter or misclassify their root causes. Broader Agent4 campaign 23,789 selected scenarios not current full-production compatibility percentage.
- All cargo builds use established shared /mnt/sharedata/cargo-target. No active artifacts deleted or duplicate execution runtime created.


## Object-guest-callback verification (frozen intermediate)

- A separate frozen shared candidate SHA `123c9ea3cadd81e865bed54c98d1181eab234193916436d22b994c1fb1d03188` passed 346/350, +84 exact gains over the prior 262/350, zero losses/unverified. Independent strict VM-only matched source, inputs and harness: `string-trim-evidence/object-callback/external-frozen/{trim-350,strict-1314,matched-summary.json}`.
- A subsequent owner build SHA `c87023ce647e31246ff2d4a7a91f38c1c588f84a73f542d6a04405527157365d` independently reproduced 346/350 and frozen Temporal 1296/1314 with zero losses/unverified. Focused callback/Temporal probes passed.
- Four remaining trim failures (two source IDs in strict/default): `trim/15.5.4.20-1-9.js` explicit undefined String wrapper; `trim/15.5.4.20-2-49.js` RegExp object ToString. Both independently reproduced and root-caused.
- Fixed String constructor omitted-vs-undefined argument, removed a shadowed obsolete RegExp prototype initializer (the later canonical implementation owns full method and accessor descriptors), and integrated a generic resumable RegExp.prototype.toString dispatch preserving source-then-flags observable property Get and guest ToString. Both interpreter and VM share pure regexp_to_string_units in runtime/regexp_protocol.rs.
- Diagnostic Temporal Rust test identified a real descriptor-identity bug not detected by the selected frozen Test262 subset. Materialized Temporal own methods now return their real stored function value rather than a newly synthesized function in Object.getOwnPropertyDescriptor; dedicated compiled VM probe passed with c870 build.
- **Latest fixes above are source-integrated but a fresh binary with all last-two and RegExp semantic changes remains pending.** Do not report 350/350 or broad RegExp gains until strict exact-ID replays.
- A new 274-scenario RegExp prototype cohort `{toString,source,flags,dotAll,global,hasIndices,ignoreCase,multiline,sticky,unicode,unicodeSets}` baseline is frozen: 66 pass / 208 fail, 0 unverified, before SHA c87023ce647e31246ff2d4a7a91f38c1c588f84a73f542d6a04405527157365d, `string-trim-evidence/regexp-before`; compare exact scenario IDs, source/harness hashes after build.


## Final frozen integrated VM strict replay — Agent2 scope

Frozen executable: `/mnt/sharedata/cargo-target/agent2-agent4-production-20261129/string-trim-evidence/last-two-repaired/external-frozen/jx`; SHA-256 `1405b71656b73c6141e06d12ce6c43e5382b8a9d29fa8614d2cba17182f861d3`. The executable was copied under before/after unchanged source binary hash checks and was replayed separately in three exact-ID campaigns. Source and harness hashes were matched against the baseline manifests; strict VM-only tier controls all passed. Evidence: `last-two-repaired/external-frozen/{matched-verdict.json,trim-350,regexp-274,strict-1314}`.

| Tracked exact-ID scope | Before | After | Gains | Prior-pass losses | Unverified after |
|---|---:|---:|---:|---:|---:|
| String trim/trimStart/trimEnd (350) | 4 | **350** | **346** | 0 | **0** |
| RegExp.prototype getter/method (274) | 66 | **256** | **190** | 0 | **18** |
| Agent4 frozen 1,314 production gate | 1,296 | **1,296** | 0 | **0** | **0** |

In RegExp, 256 passes consist of **198 verified VM executions** and 58 frontend parse-negative passes. The 18 unverified scenarios are the nine RegExp flag getter `cross-realm.js` source IDs (default and strict) that depend on unsupported `$262.createRealm`. This is an explicit Agent3 realm/host dependency; no pretend adapter or test removal was used. The current RegExp cohort has **zero failed scenarios**, but is not 274/274 verified.

Newly integrated semantic repairs: exact ECMAScript UTF-16 whitespace trimming; resuming guest ToString for object receivers; omission vs explicit undefined for `new String`; prototype method identity and dynamic this; removing shadowed duplicate RegExp prototype initializer; native getter descriptor materialization; observable RegExp.prototype.toString with canonical slash-joined lossless UTF-16 result shared by reference and VM; Temporal prototype own descriptor identity. Guest-call continuations remain inside the original register JX-VM, not AST fallback. Existing primitive fast path preserved.

Frozen 1,314 case gate is **not fully resolved** (18 prior Temporal.Instant failures: subclass/newTarget/super, static inherited subclass-ignored, relational ToPrimitive). No compatibility credit for unverified host cases. Agent 3 should own remaining execution and cross-realm host support; Agent 1 owns canonical GC/realm identity. Agent5 should independent-certify final merged production binary, complete corpus and optimized performance gates. All runtime evidence preserved without deletion.

Rust integration tests added: `tests/agent2_string_trim.rs`, `tests/agent2_regexp_tostring.rs`, `tests/agent2_temporal_method_shadow.rs` and shared runtime units. Compilation/test verdict is tracked separately from the frozen guest executable; do not infer Rust integration result from the strict scenario replay.


## Native Agent 2 build and compiled Rust integration — verified

- Independent Agent 2 fresh Cargo CLI build (shared target, offline, no default features) **succeeded**, producing `string-trim-evidence/last-two-repaired/jx` SHA-256 `0f9666ab345f745df71ab618afce9076977dd1b1a41ec1ee2158d43c090b16db`. It passed ten VM-only targeted probes including RegExp observable getters/coercion, Temporal descriptors, generic splice, and string trim.
- Its strict VM replay independently reproduced **350/350 trim** with 0 unverified, **1296/1314 frozen integration** with 0 unverified and **0 prior-pass losses**. Exact-ID manifests, binary hashes and strict tier witness retained in `last-two-repaired/trim-350`, `last-two-repaired/strict-1314` and `last-two-repaired/matched-verdict.json`.
- Additional RegExp prototype replay on that exact CLI binary: **256/274 pass**, 0 fail, 18 unverified `unsupported_host_api` for `$262.createRealm`; **+190 matched passes, 0 prior-pass losses**. Evidence: `regexp-after/summary.json` and `regexp-exact-diff.json`.
- **Compiled Rust integration: 8/8 passed, zero failed** across `agent2_regexp_tostring` (1), `agent2_string_trim` (4), `agent2_temporal_method_shadow` (2), `agent2_temporal_proto_descriptors` (1). Actual command `cargo test --offline --no-default-features --test agent2_string_trim --test agent2_temporal_method_shadow --test agent2_temporal_proto_descriptors --test agent2_regexp_tostring -j2 -- --test-threads=1`; exit 0; log `string-trim-evidence/full-integration-tests.log`.
- Two source-independent identical verified full-cohort frozen debug binaries provide redundant correctness evidence. No AST fallback, no new VM, no deletion of build artifacts, and no claim of Metal performance certification.
- Remaining 18 selected Temporal.Instant failures and 18 RegExp realm-dependent unverified scenarios remain owner-assigned; these are *not* claimed as compatible or silently skipped.


## Deterministic Node/V8 vs JX-VM differential — 1,024 strings

- **3,072/3,072 exact output comparisons matched, zero discrepancies**: 1,024 UTF-16 unit-string inputs evaluated with `trim`, `trimStart` and `trimEnd` on Node V8 and frozen JX-VM binary `0f9666ab...090b16db`. Inputs include U+0085, U+180E, U+200B, all ES whitespace, random full u16 units and unpaired surrogates. Output compares exact arrays of UTF-16 code units, not lossy UTF-8.
- Fixed deterministic seed 20261129, complete inputs and source retained at `string-trim-evidence/string-trim-1024-inputs.json` and `string-trim-1024-differential.js` (SHA-256 `83af1a88e818be8364a71082933d395835141c1893544415c43f2fc59b0ade15`), actual Node and VM outputs in `string-trim-1024-node.json` and `string-trim-1024-jx.json`.
- Execution entered and completed the VM tier once; no AST or Metal backend evidence present. This differential augments, but does not replace, strict 350-scenario Test262 evidence.


## Canonical runtime unit checks — compiled successfully

The *actual integrated* runtime implementation passed both isolated shared crate Rust suites in the canonical shared Cargo target, not just the earlier standalone algorithm: `cargo test --offline --no-default-features --lib trim_semantic_tests -j2 -- --test-threads=1` **2/2 passed**; `cargo test --offline --no-default-features --lib regexp_to_string_units_tests -j2 -- --test-threads=1` **1/1 passed**. Both commands exited zero. Exact logs `string-trim-evidence/runtime-unit-trim_semantic_tests.log` and `string-trim-evidence/runtime-unit-regexp_to_string_units_tests.log`. Together with 8/8 separate guest integration tests, **11/11 targeted integrated Rust tests passed**, zero failed.
