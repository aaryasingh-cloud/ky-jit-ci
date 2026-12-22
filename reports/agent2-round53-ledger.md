# Agent 2 — Round 53 semantic integration ledger

**2026-11-29 UTC.** This ledger distinguishes live production source, frozen compiled JX-VM evidence, and separately blocked native JX-Metal work.

## Mandatory architecture source review
- FINAL(2).md, full 1,028 lines, especially sections 3.3, 4, 13, 16, 18, 19.
- BASELINE.md, AGENTS.md, WORKTRACK.md.
- Agent4 FINAL_HANDOFF.md, production-migration-ledger.md and final-production-drift.md.
- Live runtime::context, value, object, coercion, string, temporal, regexp_protocol, collections, buffer and VM class, object, async builtin, callback, frame, continuation dispatch.
- No blanket Agent4 patch application; preserve concurrent production changes.

## Frozen accepted evidence — unchanged
- Frozen Agent2 padding binary SHA256: `ab9a3b9f783ef2d5ca166200857cea036a16d77582596314d03d1f685c010c0f`.
- StringPad selected strict VM-only Test262 **52/52**, zero unverified; UTF-16 against Node **2048/2048**, zero mismatches; direct linked targeted Rust **11/11**.
- Previous production frozen Agent4 gate **1296/1314**, 18 genuine Temporal.Instant failures, 0 unverified, 0 prior-pass losses.
- RegExp 274 strict cohort **256 pass / 0 fail / 18 unverified**, nine cross-realm source files times two; unsupported real `$262.createRealm` host API. Do not credit 18 host cases.

## Temporal.Instant root-cause classification (baseline 18)
1. Static native class inheritance: `from`, `fromEpochMilliseconds`, `fromEpochNanoseconds` each default/strict = 6 failed; original error `Undefined is not a function`. The VM heap shape for Class exposes ordinary superclass Class objects through prototype link but not native built-in callable Value as class prototype.
2. Native subclass construction and brand: `subclass.js` default/strict = 2 failed: `super()\u2019s Temporal.Instant` was a clean refusal in existing VM.
3. Subclass `add`, `round`, `subtract` each default/strict = 6 failed, caused by subclass native slot construction/brand and inheritance.
4. `get-prototype-from-constructor-throws.js` default/strict = 2 fail: `Reflect.construct` and bound newTarget's constructibility/prototype getter and original thrown object require a resumable path; Agent3 ownership.
5. `prototype/valueOf/basic.js` default/strict = 2 fail: relational opcode's ToNumber on Temporal object bypasses guest ToPrimitive; Agent3 generic callback/coercion responsibility.

## Source integration in this round (verified)
- Surgically extended existing `vm_super_call` to use the pre-existing Agent2 `instant_super_construct` → `ReflectContinuation::InstantSuper` → `instant_super_done` to retain subclass prototype, exact native Instant epoch slots, original object identity, and single-shot continuation phases. No standalone VM.
- Added native BuiltinMethod superclass fallback in both existing `vm_get_prop` and accessor-aware `vm_get_prop_or_accessor` class walk; class own fields win before inherited builtin statics, so custom overrides remain observable.
- Agent3 continuation and class constructor ownership is unchanged; generic ToPrimitive/newTarget repairs are NOT claimed.
- New Rust tests: `tests/agent2_temporal_subclass_integration.rs`.
- Pre-edit source SHA and original complete bytes preserved at `/mnt/sharedata/cargo-target/agent2-round53/preedit/`. All changes are surgical; concurrent files not reverted.

## Semantic module migration matrix
| Family | Canonical source / shared entry | State | Incomplete observable callback / native ABI dependency |
|---|---|---|---|
| Math / Number | runtime/math, runtime/number, runtime/coercion | Partial: primitive pure numerical functions | Guest ToPrimitive/ToNumeric, full special Number formatting |
| BigInt | runtime/bigint | Partial: pure integer operations | Object-valued input, return type, native slot/handle rooting |
| String / UTF-16 | runtime/string::pad_units, trim_units_range, helpers | Verified scoped pad (52), trim (350) | Other methods, proxies and accessor slow paths |
| RegExp, symbols | runtime/regexp_protocol, regexp, regexp_getters | Verified scoped getter/toString 256/274; 18 host unverified | Native realms, @@match/replace/split custom exec continuation |
| Temporal | runtime/temporal, temporal_now, VM Instant states | Partial; baseline 18 frozen failures | Subclass/super/newTarget, temporal bag getters, GC rooted native slots |
| Intl | runtime/intl, intl_datetime | Partial shared algorithm families | Guest options/locales/proxies, realm/intrinsics |
| Date | runtime/date, intl_datetime | Partial shared | ToPrimitive, getters, calendar/options |
| JSON | runtime/string JSON UTF16 quote and VM JSON | Partial shared quoting | stringify toJSON/replacer, enumeration/accessor effects |
| Arrays / species | runtime/collections::splice_delete_count, VM ops_arrays | Partial canonical generic splice and callback engines | Generic species, sparse holes, Proxy Get/Set, IteratorClose |
| TypedArrays / DataView | runtime/buffer, VM buffer adapters | Partial shared buffer view/data algorithms | Resizing/detach, ToIndex, cross-realm, atomics |
| ArrayBuffer / SharedArrayBuffer | runtime/buffer | Partial storage | physical shared GC heap/native backing, resize/safepoint |
| Map/Set, weak | runtime/collections and VM adapters | Partial | Weak identity/ephemeron relocation, iterator guest callbacks |
| Object / Reflect / Proxy | runtime/context::RuntimeContext, runtime/object/value, VM reflected continuations | Partial raw storage canonical; not full observable property API | Agent1 roots/realm/descriptor API; Agent3 traps/callback ABI |
| Promise / iterators | VM continuations, frame/root visitors | Partial | Agent3 scheduler/microtasks, IteratorClose completion and native transfer |
| Annex B | runtime/annex_b_strings | Partial shared pure methods | Cross-realm and callable accessors |
| Reference interpreter AST machine | reference/interpreter.rs | **Not eligible** for production VM migration | Oracle only; absolutely no AST execution fallback |

## RuntimeContext and JX-Metal contract (not certified)
- Canonical `runtime::context::RuntimeContext<'heap>` currently exposes own heap-bound scoped object IDs, read/write of *raw inline slots* and a few storage descriptors. These operations are NOT ECMAScript `[[Get]]`, `[[Set]]` or `[[DefineOwnProperty]]` when accessors, proxies, holes and guest effects are possible.
- Do not pass `ScopedObjectId` across a moving safepoint or reentrant callback; it contains a heap owner/relocation epoch but is not a root.
- Native entry points need rooted `Value`/handles, exception-vs-normal completion, may-suspend and phase marker, and a checked deopt/safepoint/stack-map contract. The proof compiler must not delete an observable getter or replay an effect after callback return.
- `runtime::string::pad_units` takes `&[u16]`, length and filler, returns allocated `Vec<u16>`; inputs must be pinned/copied before native safepoints, and RangeError propagated exactly.
- Temporal native functions (e.g. `construct_native`) operate on converted `NativeArg`; native Metal must use the same guest coercion continuations first and preserve intrinsic/realm/epoch slots.
- Neither common callback-capable RuntimeContext nor JX-Metal object identity, native allocation, compiled callbacks and moving-GC roots are fully certified. Agent1 Round52 native gate is 1/5. Do not equate code visibility with Metal semantic correctness.

## Evidence paths
- `/mnt/sharedata/cargo-target/agent2-round53/preedit-sha.json`
- `/mnt/sharedata/cargo-target/agent2-round53/temporal18-original-input.json` (SHA256 `03af6face5ad1d6ccb6f152a508f631d5c4d291285e8eb91a2bb9a7fb2775594`)
- `/mnt/sharedata/cargo-target/agent2-round53/regexp-crossrealm18-original-input.json` (SHA256 `63504664af6c2ba1f97eaed118facab11891f5571337591e7f4eebaf61513b0c`)
- `/mnt/sharedata/cargo-target/agent2-round53/build.log` and any later frozen replay folders, with exact binary SHA.
- `reports/agent2-string-pad-20261129.md` accepted prior migration.


---

## FINAL VERIFIED ROUND 53 — THIS SECTION SUPERSEDES PREVIOUS PENDING COUNTS

Date: 2026-11-29 UTC. This result is a **compiled JX-VM production-tree candidate**, not an AST interpreter preview or certified JX-Metal release.

**Final compiled JX-VM binary:** SHA-256 08ec2744a1f008c21b4b4fb9d238925796a69c43226a01d01831fdf911aa93c6.
Frozen executable: /mnt/sharedata/cargo-target/agent2-round53/frozen-final/jx.
The offline production Cargo CLI build (shared target, no default features) exited zero. Log: /mnt/sharedata/cargo-target/agent2-round53/build-semantic-final.log.

### Exact strict VM-only Test262 acceptance matrix

| Cohort | Before passed | After passed | After failed | After unverified | Original pass losses |
|---|---:|---:|---:|---:|---:|
| Agent4 frozen integration, exact 1314 IDs | 1296 | **1312** | **2** | **0** | **0** |
| The original 18 Temporal.Instant failures | 0 | **16** | **2** | **0** | 0 |
| String padStart/padEnd | 52 | **52** | 0 | 0 | 0 |
| String trim/trimStart/trimEnd | 350 | **350** | 0 | 0 | 0 |
| RegExp getters and toString, exact 274 | 256 | **256** | 0 | **18** | 0 |
| Reflect.construct, exact 20 | 20 | **20** | 0 | 0 | 0 |

The 18 unverified cross-realm RegExp scenarios are the same subset of the 274 getter/toString cohort, NOT 18 additional failed tests. Their reason remains unsupported_host_api for the genuine Test262 createRealm service. No fake realm, AST fallback, or verifier relaxation was introduced.

The remaining **two failures** of the frozen 1314 gate are the default and strict variants of Temporal/Instant/prototype/valueOf/basic.js. Both call VM relational comparison on an object, which bypasses observable number-hint ToPrimitive, hitting a Phase 2 unsupported conversion. Repair belongs to the **general VM guest-call continuation** and must preserve ordered symbol/valueOf/toString side effects and exception identity; do not create a Temporal-only shortcut.

Verified changes: (1) native Instant superclass construction through existing rooted InstantSuper continuation, (2) native superclass inherited static lookup through the canonical Class super Value in both plain and accessor-aware getters, (3) authoritative Temporal native internal-slot brand before mutable shape lookup, retaining method identity after own-property transitions, and (4) IsConstructor for bound targets separately from class-heritage prototype requirement, plus observable Reflect.construct newTarget.prototype getter via existing InstantNewProto continuation.

### Rust and differential verification

The actual production jx_ir rlib (SHA-256 d0abf9aef01a5ba2284df95508b362bbcc20dc311f4c3c10b55b5c0dcc86c7f7) compiled and linked **17/17 targeted Rust integration tests**, all passing: four new Temporal subclass tests; two new Reflect bound-newTarget tests; prior pad three, trim four, RegExp toString one and Temporal receiver/descriptor three. Logs: frozen-final/agent2_*-direct-rustc.log and frozen-final/agent2_*-direct-run.log. The production Cargo CLI build passed. These tests were linked using rustc --test to avoid another concurrent Cargo target lock, not misrepresented as a cargo test invocation.

The exact Node/V8 padding corpus with 1024 UTF-16 inputs across two methods matched **2048/2048** output arrays with zero differences, using this frozen new VM binary. The VM tier entered/completed markers are present. Input script SHA-256 92371ec3ccc1caec74662e21b500755c1c98ca6302bb906b8b4082e49cbdc400.

A small diagnostic VM-only pad workload (three independent 30k-iteration process runs) produced checksum 3960000 in every old and new run: old median 0.47 seconds, final median 0.46 seconds. Peak RSS samples old 13568/13824/13696 KiB, new 14336/14208/14464 KiB. This includes startup overhead, uncontrolled concurrent server loads, and concurrent unrelated code changes; it does **not** establish a controlled optimization, production release speedup, or Metal performance. Evidence: frozen-final/perf-pad-vm-only.tsv.

### Canonical semantic and native ABI dependencies still outstanding

- **RuntimeContext / Agent1:** Current runtime/context.rs offers checked borrowed storage, not a single observable Get/Set/Proxy/ToPrimitive guest-call surface. A scoped object ID is not a root, is bound to its heap owner and relocation epoch, and is invalid after moving GC. Native Metal must use rooted guest values and precise safepoints, canonical native Temporal internal slots, single heap/realm/object identity and original exception completions.
- **Guest-call protocol / Agent3:** General ToPrimitive, ToNumber and ToPropertyKey must be resumable, keep left-to-right relational effects exactly once, and support iterator close, Proxy getters, species constructors and callback exceptions. The two remaining Temporal failures and all 18 real cross-realm RegExp host cases are still separate verified dependencies.
- **Agent2 other families:** RegExp custom exec/symbol protocols, JSON toJSON/replacer, Array species, typed buffer callbacks, weak collections and Intl/Date property bags are partially integrated, not fully certified. Pure runtime helper visibility alone does not prove native Metal ABI or callback reentrancy.
- **Agent5 verification:** Full official Test262, broad GC stress, Metal-only native object identity, AOT release compiler gates and Node/V8 optimized end-to-end benchmarks were not run as part of this checkpoint.

Evidence summary: /mnt/sharedata/cargo-target/agent2-round53/frozen-final/matched-verdict-final.json. All exact IDs, original Test262 source and harness hashes were compared for the tracked cohorts. No accepted StringPad code or frozen binary was overwritten.

**Conclusion:** 16 original Temporal failures genuinely recovered, 0 original passes lost, 1312/1314 final selected VM gate; 2 semantic VM failures and 18 separate RegExp host-unverified remain. The overall ECMAScript semantic and Metal production migration is NOT complete.
