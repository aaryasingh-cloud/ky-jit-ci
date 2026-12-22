# Agent 2 — Round 55 realm implementation and canonical property ABI
Date: 2026-11-29 UTC
Status at this writing: New Round 55 source is present in the LIVE production tree, **not yet independently production-build verified**. The frozen Round54 CLI remains unchanged at SHA256 5a39496d3713e454dfb0e5a60138699dccde9a6d5de2d7a652bb7c279763099f.

## Scope and source files
- New src/vm/realms.rs creates genuine RealmRecord identities on the SAME canonical indexed JX-VM heap, each with a separate allocated global, ordinary object/prototype graph, native intrinsics and foreign function home-realm provenance. No separate VM/heap and no artificial RegExp.prototype shape copy.
- The existing JX-VM native intrinsic builder allocates ALL per-realm native prototypes. ObjectRef identity is compared rather than shape name for RegExp prototype getters, error constructors, and cross-realm instanceof. RegExp and Error constructor functions carry a distinct home-realm identity. Foreign RegExp, Object, Array, Date and Error construction is routed into EXISTING canonical VM constructors, then rebinds the correct home prototype; unsupported guest-observable constructor callbacks fail closed.
- Guest call dispatch in src/vm/interpreter.rs, src/vm/ops_async.rs, and native property retrieval in src/vm/ops_objects.rs route foreign method calls to the native function home realm, preserve actual receiver and return/throw identity and restore prior realm context after native return.
- Existing TypeError and other error prototype builders now allocate actual Error-prototype inheritance links (TypeError.prototype → Error.prototype → Object.prototype). Foreign error prototype has a real own constructor referring to its tagged foreign TypeError constructor. Primary single-realm instanceof keeps the prior specialized shape/brand fast path until a foreign realm is created.
- VM GC in src/vm/helpers.rs gathers all realm-owned globals/prototypes/native function values as strong roots and remaps all relevant ObjectRefs after moving collection.
- The original lowerer seeds $262.createRealm as a REAL VM-owned native host method via GetEnv, not as the old throwing placeholder. The trusted strict Test262 host runner is UNMODIFIED until independently verified engine semantics permit switching it.
- New src/vm/semantic_property.rs exposes a Rust-only shared SemanticPropertyOp semantic adapter for OrdinaryGet, OrdinarySet, GetOwnProperty, DefineOwnProperty, Delete, HasProperty, GetPrototypeOf, SetPrototypeOf and effectful ToPropertyKey. This delegates to EXISTING observable Reflect/Proxy/getter/setter/descriptor implementation and ReflectContinuation. Native GcHeap fields are callback-free; no new duplicated physical storage semantics.

## Agent 1 integration boundary
Agent 1 owns the canonical native physical GcHeap and rooting. The VM semantic heap and native physical GcHeap are STILL not one physical owner. A foreign realm Value::Object ObjectRef remains a root in the present semantic heap; neither bare ObjectRef nor ScopedObjectId is a stable native handle across moving collection. Native operations must not perform observable [[Get]], [[Set]], [[DefineOwnProperty]], or Proxy operations using NativeOrdinaryContext raw slots; they must return to the VM property continuation. No claim of full JX-Metal or canonical physical-heap completion.

## Agent 3 integration boundary
Agent 3 owns VM bytecode call frames, guest reentrancy, continuation and exception transport, exact-PC resume, native-to-VM transfer, and future home-RealmID on every user function and suspended activation. Current foreign native builtins retain realm via their Value::BuiltinMethod method identifier. Foreign guest closures, realm execution contexts with realm-specific evalScript, and *all* nested foreign native callbacks are NOT done. A foreign built-in that needs to push a guest call currently fails closed rather than discarding home-realm context. Do not mark full function [[Realm]] semantics complete.

## Exact tests prepared
- tests/agent2_round55_realms.rs: distinct global/constructor/prototype identity; home-realm foreign getter/TypeError identity; per-realm source getter success/failure; global writes isolation; forced moving-GC root relocation; foreign new RegExp/Error/Array with exact prototypes; function home-realm Function.prototype and Error constructor prototype inheritance.
- tests/agent2_round55_semantic_property.rs: direct delegation of property read/write/has/delete, own descriptor, define own, get/set prototype, and primitive ToPropertyKey.
- reports/agent2_round55_crossrealm_campaign.py: strict official original 9 × 2 RegExp cross-realm scenarios with a special REAL JX VM-host capture prelude, 8 tier-assurance controls and exact source/harness hashes. No fabricated cross-realm RegExp.prototype. The original trusted verifier remains unchanged.

## Compilation blocker and safe isolated workaround
The first actual production CLI Cargo build failed with six unrelated Rust Send errors in src/reference/interpreter.rs run_program scoped-thread and src/reference/interpreter/shadow_realm.rs realm_request scoped-thread, involving raw native GC headers/buffers and braun module pointers. These files are owned/modified by other agents. Agent 2 did not overwrite them or add an unsafe Send impl. A separate 49MB isolated copy at /mnt/sharedata/cargo-target/agent2-round55/isolated-tree has a *clearly marked compile-only reference/AST thread-workaround*, enabling VM bytecode implementation testing without altering production. These isolated AST workarounds DO NOT certify reference/AST ShadowRealm, future VM production compile, or native Metal. The actual VM source edits are live and individually diff-checked. Accepted Round54 production evidence preserved.

## Frozen Round 54 accepted benchmark and evidence
Original accepted 1314/1314 strict VM-only, 364/364 relational, 18/18 Temporal, 52/52 pad, 350/350 trim, 20/20 Reflect.construct, 256/0/18 RegExp, 24/24 Rust, 2048/2048 Node/V8 UTF16 differential. All accepted baseline artifacts must be compared by exact IDs, test source SHA, harness SHA and pinned executable hash. No AST fallback, optimistic counts or host-unsupported status conversion allowed.

## Pending proof
No Round55 JX executable SHA or Test262 recovered count until the isolated verified VM build, after which a true live-production build and unmodified baseline replay are still separately required.

## Round 55 intermediate verification — 2026-11-29 11:02 UTC

This section supersedes the earlier initial status of no Round 55 binary.
An isolated VM-only CLI compiled successfully, SHA256
63b4f6a1449d3f0edb9c96cf89c93fae8429db837ec81bce5fbeb50ae9fca84e.
Only the AST/reference Send workaround is isolated; VM bytecode execution
has no AST fallback.

Exact strict campaigns using immutable JX CLI and source/harness manifests:
frozen Test262 1,314/1,314; relational 364/364; Temporal.Instant 18/18;
padding 52/52; Reflect.construct 20/20; RegExp with the real native
JX-host createRealm adapter 274/274; the formerly unverified original
cross-realm nine Test262 files times two flags 18/18. Node differential
26/26 relational, 2,048/2,048 UTF-16. The unmodified legacy host runner
still reports RegExp 256 passed and 18 unverified because its own test
host JS intentionally overrides createRealm with an unsupported stub.
The independent JX-host-enabled strict audit has zero such exclusions.

Two trimming regressions (348/350) both belonged to the same original
Error-object ToString case with default/strict flags. They were traced
to inheriting Object.prototype.toString after real error prototype
linkage; the LIVE source now puts Error.toString as an own method on the
canonical Error.prototype. A new pinned build and replay are pending.

New Rust tests at intermediate candidate: 8/9 realm, 1/2 semantic
property. The foreign Array instanceof primary Array bug was fixed using
home-realm prototype-chain identity; native function instanceof now
checks Function/Object realm. The semantic ToPropertyKey Int index
encoding leaked through the public adapter; a shared helper now emits
the spec String or Symbol and preserves UTF-16. Further new tests
cover guest callback receiver, accessors, throws, GC remap and standard
global intrinsic property descriptors. These updates await the final
pinned binary.

The current physical native GcHeap migration is Agent 1's dependency.
Exact-PC guest realm switching for foreign JavaScript functions, evalScript,
and suspended foreign native callbacks is Agent 3's dependency. No claimed
completion of cross-realm guest eval or Metal ABI.
