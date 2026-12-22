# Agent 2 Round 62 — Real foreign global Script semantics and native guest-array callback continuations

Checkpoint: 2026-11-29 UTC. Production JX/Kyvelix JX-VM; other agents' source and evidence preserved.

## New implementation in the canonical JX-VM
- Host createRealm owns an actual uniquely allocated RealmRecord.global_lexical declarative environment, GC-rooted and remapped using existing VM roots and native root bridge. Its outer environment is the foreign global object. No shadow heap or AST interpreter.
- Foreign HostEvalScript runs verified append-only register bytecode using a persistent lexical record. Top-level let, const and class names survive across separate scripts without becoming globalThis properties; closures observe later updates; their references survive moving GC. Declaration collisions are preflighted, producing home-realm SyntaxError; immutable writes produce home-realm TypeError. var and hoisted functions still escape to realm global.
- Indirect foreign eval instead creates a fresh EvalDeclarativeEnvironment outside the persistent global lexical record, so existing Script names are visible but its own let/const do not escape.
- Foreign native Array.from, Array.map, Array.filter, Array.some, Array.reduce and related methods use existing verified guest-call frames and explicit ArrayForEachState.native_realm scalar metadata. The home realm is retained on each parked frame, not a sticky Interpreter global. FunctionProto.call forwarding is admitted only when an actual, typed, rooted array continuation and a single guest frame are present. Array.from result and Array species retain their constructor/prototype semantics. Native errors after reentry get home-realm identity; guest-thrown errors retain their original identity.
- Other foreign natives with guest continuations remain fail-closed.

Owner-safe touched production files:
src/vm/realms.rs
src/vm/eval.rs
src/vm/ops_arrays.rs
src/vm/ops_calls.rs
src/vm/ops_classes.rs
src/vm/native_root_bridge.rs (existing fixture field only)
src/lower/semantic_to_bytecode.rs

New tests:
tests/agent2_round59_global_script.rs
tests/agent2_round60_foreign_array_callbacks.rs
tests/agent2_round61_global_lexical_semantics.rs

## Fresh verified evidence
- Round59 immutable snapshot 12/12 new global Script tests passed, pre/post source hash stable, see /mnt/sharedata/cargo-target/agent2-round59/reconciled/rust12.log.
- Round60 intermediate immutable snapshot 4/12 callbacks passed, eight outer FunctionProto.call forwarding failures (not promoted), see /mnt/sharedata/cargo-target/agent2-round60/reconciled/rust24.log.
- Round62 immutable source: 905 source/test/bench files, see /mnt/sharedata/cargo-target/agent2-round62/reconciled/SOURCE_MANIFEST.json.
- Round62 corrected targeted: 34/34 passed (12 Script, 12 array callbacks, 10 indirect eval and immutable), including nested cross-realm callback, exceptions, callback once-order, moving GC.
- Round62 expanded accepted Rust suite: 93/93 passed in 17 distinct integration suites, zero failures; /mnt/sharedata/cargo-target/agent2-round62/reconciled/rust-all.log.

## Remaining checks / do not promote untested results
- Pin production JX CLI and replay frozen 1314 original Test262 scenarios using SHA256-pinned trusted completion-witness assessor, explicit VM-only tier and original source hash witnesses. Prepared script /mnt/sharedata/cargo-target/agent2-round62/reconciled/verify_all.sh; output strict-frozen1314.log and gate-frozen1314-explicit-vm/summary.json.
- Independent 20 foreign-realm external probes against the same pinned binary via probe_vm20.py, compared to Round58 17/20 baseline, with zero new regressions.

## Native backend owner boundaries
Agent3 separately proved restricted real LLVM-to-VM A-E machine-code execution. General compiled native-to-VM async/generator suspension and resumption F, post-register allocation derived-pointer stack maps, unrestricted cross-realm compiled guest callbacks, full native GcHeap tracing, and production-tier default admission remain NOT CERTIFIED. This implementation is actual bytecode VM continuation, not falsely renamed general native Metal producer completion. Preserve fail-closed guards until real compiled proofs. The 1314 selected frozen Test262 cohort is not the full 104193-case global compliance score.

## FINAL ACCEPTANCE (supersedes the pending-gate section above)

Source and binary are frozen and independently hash checked before and after the acceptance campaign:
- **Production pinned JX-VM executable SHA256:** 681fc89fc7db835fdb26b7152e665943fec8344de29ad6e28ba532d0be2a8b3d
- **Source/test/bench manifest:** 905/905 source hashes unchanged.
- **Targeted corrected realm suites:** 34/34 Rust PASS.
- **Expanded legacy + new Rust suites:** 93/93 PASS across 17 suites, 0 fails.
- **Frozen strict VM-only Test262:** **1314/1314 PASS**, 0 failed, 0 unverified, original source SHA and independent completion witness verified. This is the selected immutable cohort, not the full global Test262 rate.
- **Independent cross-realm CLI probes:** **20/20 PASS**, versus Round58 17/20 (5 recovered relative to initial 15/20), no regressions.
- **Performance/throughput:** not certified on this heavily loaded server. VM-only mandelbrot exceeded an attempted 40-second diagnostic bound. Preserve previous performance data; do not infer an engine slowdown from a contended VPS diagnostic.
- **General compiled native-to-VM suspended F:** still unimplemented/unverified by Agent3 owner contract. No full Metal integration claim.

Machine-readable evidence:
/mnt/sharedata/cargo-target/agent2-round62/reconciled/ROUND62_FINAL_ACCEPTANCE.json

## Bounded benchmark correctness diagnostic

Frozen Round62 VM-only fib printed **832040**, identical to the Node 22 oracle with host print wired to console.log; file /mnt/sharedata/cargo-target/agent2-round62/reconciled/fib-output-parity.json. This is OUTPUT parity only, not throughput parity. VM-only mandelbrot reached the 40s bound on the heavily loaded VPS and is not counted as a performance pass or regression.
