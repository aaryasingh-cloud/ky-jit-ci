# Agent 2 Round 58 — foreign Realm semantics, immutable verification and native continuation boundaries

Date: 2026-11-29. Work resumed after Agent 2 context exhaustion.

## Accepted and independently checked

- Round 57 pinned source: 53/53 Rust tests pass across 13 suites; source-stable evidence in /mnt/sharedata/cargo-target/agent2-round57/reconciled/ROUND57_PINNED_RUST_RESULTS.json.
- Nine dedicated foreign realm/guest activation CLI scripts passed under strict VM execution. A separate 20-case probe set passed 15/20; remaining five are enumerated below. Evidence in /mnt/sharedata/cargo-target/agent2-round57/extra-realm-probes/results.json.
- Round 58 pinned source: six new Rust integration cases pass, zero fail, from 902 immutable source files. Evidence under /mnt/sharedata/cargo-target/agent2-round58/reconciled, including ROUND58_SOURCE_MANIFEST.json and round58-rust6.log. Do not conflate the two snapshots.

## Production changes in Agent2-owned sources

1. src/vm/eval.rs (SHA256 a527d33cf7584307f82a4dbd6b0ee85af0b44a1d7a94377c5330112a707e42ee): compute eval Script home Realm before parsing, propagate it into seven compile or verify error branches and use realm-specific SyntaxError. Fresh tests verify constructor/instanceof identity on both malformed syntax and invalid new.target.
2. src/vm/realms.rs (SHA256 0f650260880af9f8a58afd435bb28f166591b8bf3b8123358dc6f4d58b8bbf84): for direct (non-Pushed) results of foreign native Object.keys, Object.values, Object.entries, getOwnPropertyNames, getOwnPropertySymbols and Reflect.ownKeys, use home realm Array.prototype. Object.entries' inner pairs are also home-realm arrays. Array.map/filter species are NOT rewritten. Preserve the current Pushed fail-closed guard.
3. tests/agent2_round58_foreign_eval_builtins.rs: six independently compiled VM integration tests. Original source backup under /mnt/sharedata/cargo-target/agent2-round58/backup.

No new VM, shadow heap, AST interpreter fallback, callback replay, GC bypass or overwriting Agent3-owned native continuation code.

## Real unresolved defects

- Global lexical persistence: a foreign evalScript global let binding is not visible to later evalScript calls (whereas var and guest closures work). Requires a persistent declarative environment per Realm, not just a global object field.
- Cross-realm native guest-callback Array.prototype.map and Array.from currently deliberately reject when the builtin returns BuiltinOutcome::Pushed. Correct acceptance requires home RealmID persisted in the parked native callback frame, with constructor/species selection, closure env, roots, nested calls, exception identity and GC remapping. Never make native_call_realm globally sticky: it is a transient dynamic hint and loses the realm on callback reentry.
- Agent3 separately proved a restricted real LLVM V2 A-E physical object and moving-GC path (16/16 in r4g). Full general JX-Metal tier admission, async/generator suspended F, generic post-RA derived-pointer stack maps and non-primary RealmID compiled activation remain unproven; see reports/agent3-round56-real-metal-v2-runtime-handoff-20261129.md.

## Fresh pinned Round 58 acceptance results — complete

- 14 targeted Rust integration suites: **59/59 passed**, zero failures, exit 0 (round58-rust59.log).
- Source manifest: **902/902 hashes verified before and after build**, unchanged.
- Production CLI pinned SHA256: **a416af915e0beef929548844191c51147ed1e2373e51ab2d7c34ce3d95b43f0f** (jx-production-pinned).
- Original frozen strict Test262 exact scenario replay: **1314/1314 verified pass, zero failed, zero unverified**, using explicit --tier=vm-only, the unmodified original Test262 source hashes and SHA256-pinned independent trusted completion-witness assessor; gate-frozen1314-explicit-vm/summary.json and round58-frozen1314-explicit.log. This is the frozen selected cohort, NOT a complete 104193-scenario score.
- Independent external strict VM probes: **17/20 passed versus prior 15/20**, two genuine new passes (foreign SyntaxError identity, foreign native Object.keys array prototype), **zero regressions**. The remaining three failures are persisted global let, foreign native Array.from guest callback and foreign Array.map guest callback; see round58-vm20-probes.json.
- A separate first-pass audit launched the CLI without forcing explicit VM tier and conservatively labelled all cases unverified for missing tier evidence. That superseded diagnostic is not the finalized gate; the explicit VM-only pinned gate above has correct exclusive tier evidence.

Full general native-to-VM F and foreign native Pushed callback continuation remain open as owner-specific dependencies; these targeted Round 58 semantics are accepted, not engine-completion certification.

## Agent3 owner interface contract

Retain exact foreign native callee RealmID in actual parked frame/continuation state, plus closure env, canonical Value roots, physical GcHandles, callback receiver and arguments, callsite PC, effect phase, native spill/stack map, caught/uncaught errors and generator/async suspension identity. Reentrant foreign getter and nested callback must not double-execute side effects; F requires an actual compiled suspended activation resumed after moving GC.
