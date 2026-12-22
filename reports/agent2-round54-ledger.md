# Agent 2 Round 54 — Canonical Semantics, Genuine Realms and Verification

Date: 2026-11-29 UTC
Scope: existing production JX-VM. Not a new VM, not AST interpreter fallback and not a certified JX-Metal runtime.

## Accepted source baseline and architecture
Read the full FINAL(2).md (1028 lines), BASELINE.md, AGENTS.md, WORKTRACK.md, Agent 3 continuation and frame definitions, Agent 1 RuntimeContext and its semantic strong-root ABI, the previous Agent 2 15-family migration ledger and existing VM property/coercion paths. Agent 4 handoff remains authoritative for original scenario provenance.
Preserved original Round 53 executable SHA256 08ec2744a1f008c21b4b4fb9d238925796a69c43226a01d01831fdf911aa93c6 under /mnt/sharedata/cargo-target/agent2-round53/frozen-final/jx.

## Canonical semantic integration — actual production source changes
- src/runtime/coercion.rs: a single pure PrimitiveHint and PrimitiveLookup state machine, with ordered Symbol.toPrimitive, valueOf, toString selection and hint names. Number and Default hints test valueOf before toString; String hint tests toString first. No guest callbacks in pure runtime.
- src/vm/ops_async.rs: existing VM Reflect guest callback path now also handles a rooted Relational continuation. The state contains left and right values, operation, current side and next lookup stage; both operands are visited and remapped by the moving-GC frame tracer. Accessors, Proxy get traps and guest method calls suspend and resume through original VM continuation infrastructure. No observable effect is replayed after callback return. Existing RegExp/Temporal ToPrimitive slow paths reuse the same pure decision table.
- src/vm/interpreter.rs: Lt, Le, Gt, Ge dispatch uses resumable ToPrimitive with number hint for object-valued operands, and the existing strict primitive/BigInt/UTF-16 comparison helper for fast paths. finish_call writes final Boolean to original bytecode destination and advances once.
- src/vm/helpers.rs: CmpOp implements Debug for continuation metadata. No duplicated bytecode execution engine.
- No reference-interpreter execution fallback, separate heap or new native object representation introduced.

Pre-edit source bytes and digest ledger: /mnt/sharedata/cargo-target/agent2-round54/preedit/.

## Verified production Round 54 build candidate (before primitive fast-path refinement)
Shared target, offline, no default features CLI cargo build succeeded exit 0.
Build log: /mnt/sharedata/cargo-target/agent2-round54/build-relational.log.
Pinned executable: /mnt/sharedata/cargo-target/agent2-round54/after/jx.
SHA256 bc0c6eb9a53669e4d50b7a39aaa61282f9382f964e6ef55d32e09ffceac1d1fe.

## Strict VM-only Test262 — exact before/after matched IDs and unchanged source/harness
| Frozen scenario cohort | Prior pass | After pass | After fail | After unverified | Recovered | Prior pass losses |
|---|---:|---:|---:|---:|---:|---:|
| Original Agent 4 1314 | 1312 | 1314 | 0 | 0 | 2 | 0 |
| Original Temporal.Instant failed subset 18 | 16 | 18 | 0 | 0 | 2 | 0 |
| New relational expressions 364 | 324 | 364 | 0 | 0 | 40 | 0 |
| String.padStart/padEnd 52 | 52 | 52 | 0 | 0 | 0 | 0 |
| String.trim and aliases 350 | 350 | 350 | 0 | 0 | 0 | 0 |
| Reflect.construct 20 | 20 | 20 | 0 | 0 | 0 | 0 |
| RegExp getters and toString 274 | 256 | 256 | 0 | 18 | 0 | 0 |

The 18 separately replayed RegExp cross-realm scenarios are the same unverified entries within RegExp274, not additional failed tests. All still return reason unsupported_host_api for genuine createRealm. Do not claim 18 JX passes from the independent Node oracle.

Exact IDs, Test262 original source and harness and compiled JS SHA checked; eight VM tier controls passed. No AST fallback. Matched JSON: /mnt/sharedata/cargo-target/agent2-round54/after/matched-scenario-ledger.json, SHA256 20b062dc187f9c7bf36559252d9c622b7d3cfabb7911367480d30dbd23a4cdbd.
All 8 cohorts preserve their own manifest.json, results.jsonl and summary.json under the after/ directory.

## Rust integration and Node/V8 differential
8 Rust integration files compiled and linked directly against actual production JX runtime library SHA256 1d03fec33347c6d7469d073ad230e489523ade05d3f161d61116dd60760ec250. 22/22 tests pass, including 5 new relational tests checking Symbol.toPrimitive hint and observable access order, fallback when valueOf returns an object, original exception object after getter/callback, exactly once callback execution, right-side mutation after left, and Temporal valueOf TypeError behavior. Compiled logs: after/agent2_*-direct-{rustc,run}.log.
27 adversarial JavaScript output rows compared against Node/V8. One Temporal case excluded because the installed Node v22 does not expose Temporal; all 26 remaining comparable rows match in normalized exception constructor or result and full callback-effect order. Two error messages differ; this is not a byte-for-byte diagnostic-string match. Evidence: after/differential-report.json and reports/agent2-round54-relational-differential.js.
Earlier 1024 UTF-16 inputs times two padding methods: 2048/2048 exact output arrays, zero mismatches against Node/V8.

## Physical native/realm integration — NOT complete
True second realm requires isolated global and intrinsic tables; distinct RegExp.prototype and TypeError constructor identities; foreign getter functions preserving home realm; cross-realm rooted guest values and moving-GC relocation; a genuine independent host createRealm implementation with evalScript. The current single-Interpreter builtin_protos and reference AST fake/alias global cannot satisfy these requirements. The trusted verifier correctly leaves all 18 cross-realm cases unverified.
Independent Node vm.createContext oracle reports 18/18 cross-realm getter directions with separate intrinsics. This is NOT JX proof.
Details: reports/agent2-round54-abi-and-realms.md, alongside Node oracle reports/agent2-round54-crossrealm-node-oracle.cjs.
Agent1 RuntimeContext currently exposes borrowed raw slot access, not all observable ECMAScript [[Get]]/[[Set]]/Proxy and never native callback phase. Agent3's verified guest frame and exception continuation remains the owner of callback suspension and state remapping. Future Metal entry needs rooted canonical Value and CanonicalRoot, home realm, number/string/default hint, Normal/Throw/Suspend completion and exact safepoint + stack map. These are interface requirements, not currently exported native production ABI.

## Selected 15-family migration status
The JSON ledger from Round 53 remains the source of truth for all 15 semantic families. Shared coercion and selected Temporal/RegExp integration improved; all other families remain partially integrated, with unresolved callbacks, runtime ownership and native Metal issues. Passing the 1314 selected VM cohort is not an all-Test262 or native-compiled compatibility claim.

## Performance evidence and refinement
Primitive comparison diagnostic workload 300000 iterations, three process-level VM-only trials: Round 53 median 4.17s, Round 54 first candidate median 4.38s, same checksum 502100. VPS concurrent load and process startup make this non-controlled; the observed approximately 5.0% slowdown cannot be ignored nor be attributed with certainty.
An avoidable duplicate VM register read in the primitive relational fast branch was found; optimized source reuses the already fetched primitive Values and the identical canonical compare helper. Separate recompilation and complete replay are required before accepting that refinement. The first Round 54 compiled executable is immutable.


---

## Final compiled fast-path production checkpoint (supersedes earlier pending-build wording)

Date: 2026-11-29 UTC. Source was changed further after the first verified Round54 binary: the primitive relational opcode now reuses its already-read operands, rather than fetching them again by calling the generic cmp opcode wrapper. The original number/BigInt/UTF-16 comparison helper remains unchanged and is shared with the generic guest-coercion path. All concurrent agent files remain preserved; no bulk reset or forced patch replacement.

Optimized production-tree JX-VM binary:
- Frozen file /mnt/sharedata/cargo-target/agent2-round54/after-fast/jx.
- SHA256 5a39496d3713e454dfb0e5a60138699dccde9a6d5de2d7a652bb7c279763099f.
- Successful production CLI Cargo build (offline, no default features, shared target) exit 0 at /mnt/sharedata/cargo-target/agent2-round54/build-primitive-fast.log.
- Its actual linked production Rust library is frozen at after-fast/libjx_ir.rlib SHA256 b881e1af34c0cbdf48c8b2d2c213fce1081a4298adf4ed13d0d984c54cfb4b7f.
- Source post-build/current SHA and caution about concurrent checkout at after-fast/source-verification-sha256.json.
- Exact accepted matched-before/after Test262 report at after-fast/matched-scenario-ledger.json. No original source, harness, scenario ID or compiled JS hash drift was accepted.

### Final strict VM-only production regression
The same official frozen 1314 Test262 scenarios: **1314 passed / 0 failed / 0 unverified** and **0 previously passing losses**, independently replayed on the optimized binary.
The original Temporal 18 scenarios: **18 passed / 0 failed / 0 unverified**, including default and strict valueOf comparison failures.
The 364 general relation tests: **364 passed / 0 failed / 0 unverified**, +40 compared with the Round53 binary, without losses.
StringPad: 52/52; trim family: 350/350; Reflect.construct: 20/20.
RegExp getters/toString: 256 passed / 0 failed / **18 unverified**. The separate 18-case cross-realm replay is the exact same 18 unverified scenarios, not extra failures. No fake realm, AST fallback or verifier relaxation.
All eight strict tier controls and unchanged-source/harness/compiled-script checks passed.

### Integrated Rust / Node differential
**24 / 24 compiled and directly linked Rust tests passed**, from nine test files, including two new pure runtime coercion-table tests and five adversarial relational guest-callback tests. They were linked with rustc --test against the frozen compiled production runtime library; this is not a claim that cargo test ran under the shared build lock.
Node/V8: 26/26 comparable relational scenarios have matching JS result or exception type and exact callback effect order, excluding one Temporal test unsupported by installed Node v22. Two TypeError messages differ as ordinary diagnostic strings. Node/V8 UTF16 padding outputs: 2048/2048 exact array comparisons, 0 mismatches.
Full logs: after-fast/verification-complete.log, after-fast/agent2_*-direct-{rustc,run}.log, after-fast/jx-relational.log, after-fast/jx-padding1024.json.

### Performance diagnostic — disclose remaining cost, no misleading speedup
The paired/reordered VM-only primitive numeric comparison benchmark used 300000 loop iterations and identical output checksum 502100 across all runs:
- Round53 old: 4.22, 4.17, 4.18 seconds (median **4.18s**).
- First Round54: 4.50, 4.33, 4.30 seconds (median **4.33s**).
- Refined Round54: 4.32, 4.30, 4.36 seconds (median **4.32s**).
The narrow refinement makes a small difference in the expected direction compared with the first candidate, but **does NOT regain Round53 timing** (roughly +3.3% slower in this uncalibrated VPS diagnostic). Process launches, concurrent Rust builds, other agent source changes and small sample size confound causal attribution; there was no isolated optimized AOT or Metal benchmark. Evidence: after-fast/perf-primitive-threeway.tsv. Profiling and guarded dispatch specialization remain an assigned performance follow-up; no performance improvement beyond these numbers is claimed.

### Incomplete dependencies (unchanged)
Genuine JX cross-realm createRealm remains UNSUPPORTED, and 18 RegExp cases remain UNVERIFIED. The Node vm.createContext reference oracle passes 18/18 but does not count toward JX. A real realm requires distinct intrinsic constructors/prototypes and RegExp getters carrying their home realm, canonical object owner identities/roots, exception constructors by realm, independent eval and host support from the VM/test harness; cannot be emulated with a fabricated second prototype.
Agent1 RuntimeContext currently exposes raw storage and strong-root facilities, not observable [[Get]], Proxy and guest continuation semantics. Agent3's existing VM continuation is used for relational ToPrimitive; the broader native callback and full operator semantic migration remains incomplete. Metal-only object identity, compilation, callbacks, deopt safepoints and GC ABI are NOT certified.
All other entries in the 15-family ledger remain partially integrated; 1314/1314 means this particular frozen exact-ID VM gate, NOT 100% ECMAScript/Test262/Metal conformance.

Verification verdict: **Accepted targeted JX-VM milestone** on frozen executable 5a39496d3713e454dfb0e5a60138699dccde9a6d5de2d7a652bb7c279763099f; cross-realm and full native semantics explicitly open.
