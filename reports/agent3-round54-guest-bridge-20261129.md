# Agent 3 — Round 54: VM guest coercion and cross-tier integration

Date: 2026-11-29 UTC. Source under live multi-agent integration.

## Specification and ownership
Read full FINAL(2).md (Library) §§0-20, VPS BASELINE.md, AGENTS.md, WORKTRACK.md, pc_ssa.md and current Agent 1 R53/R54, Agent 2 R54 and Metal exit contracts. Existing JX-VM only; no extra VM, heap or AST fallback.

Agent 2 owns canonical ECMAScript helper semantics; Agent 3 owns VM guest callback mechanics, native-exit receiver and roots; Agent 1 owns indexed/physical heap and GC; Metal owns codegen and native exit metadata.

## Canonical relational ToPrimitive
Agent 2 Round54 implemented common runtime/coercion.rs PrimitiveHint, PrimitiveLookup and primitive_lookup_key. Number/Default order: @@toPrimitive -> valueOf -> toString. String order: @@toPrimitive -> toString -> valueOf. The VM ReflectContinuation::Relational stores left/right operands, effect stage and getter/call state, using existing vm_get_until_proxy/reflect_callback/reflect_suboperation. This preserves receiver this, hint, observable call order and exception identity; do not introduce a Temporal workaround or competing conversion helper.

Agent 3 added 15 differential/host-coercion tests in tests/agent3_round54_coercion.rs: correct hint and receiver, getters, Proxy traps, early TypeErrors, both-operand order, nested callbacks, BigInt, NaN/-0 and Temporal.Instant comparison. 14/14 relevant cases passed the Node.js v22.23.5 oracle. Node's installed build has no Temporal.Instant, which remains JX-only. These are oracle checks, not certified JX results.

## Root ownership bug repaired
The Round53 native transfer receiver accepted canonical GC root receipts on success but stranded them when the native state validation rejected after native observable effects. Agent 3 patched src/vm/interpreter.rs so rejected NativeVmExit consumes its submitted CanonicalRoot tokens: each valid root is released once even when receipts duplicate, while foreign-heap handles cannot be released by another heap. Script-entry replay remains permanently forbidden after native effects. Unreported roots cannot be discovered or freed by this receiver: the producer MUST submit every owned root. Added three negative root-receipt tests plus one forced moving-GC test for a parked Key/ToPrimitive guest callback, increasing 11 to 15 receiver tests. Changes touch existing VM only, no new GC or allocation representation.

## Metal producer exact blocker
The current LLVM JxTransferRecord is a 56-byte legacy C4 machine location envelope, not the full typed NativeVmExit. The backend still lacks:
- Verified bytecode version and complete module hash, function identity, full VM activation stack, PC and after-effect/throw phase.
- Logical SSA-value-to-VM-register mapping with decoded real runtime Value and finalized PHYSICAL GPR number/stack slot, not RegClass or fabricated Stack(0).
- Original receiver, lexical environments, constructor/this, get/set/Proxy/iterator/Promise/async/generator pending callbacks and full exception/finally state.
- Native canonical object owner identity, moving-GC epoch and strong root receipts, derived/base relocation, live materialized virtual object identities.
- Realm/host record, guard witness, enforced lease dispositions and native code lifetime metadata.
- An implementation of the unresolved jx_deopt_transfer import that actually extracts the machine state and transfers without replay.

Agent 1 R54 NativeOrdinaryContext adds rooted raw fixed-shape slot operations on existing native GcHeap, but general JX-VM Value::Object still uses indexed semantic Heap. Native GcHandle is not interchangeable with VM ObjectRef or semantic CanonicalRoot. No cross-tier identity or moving native GC certification. Native object/callback variants must decline until physical ownership, final stack map and guest continuation are correct.

## Genuine realms
JX-VM still owns one builtin_protos map and global_env per interpreter; functions lack a home-realm identity. Creating a separate Interpreter creates a separate heap with aliasable numeric ObjectRef indices, not lawful cross-realm JS reference semantics. Test262 createRealm remains explicitly unsupported. Agent 2's 18/18 Node vm.createContext reference oracle is NOT JX passing conformance. A real solution needs realm IDs and intrinsic records, independent global/RegExp.prototype/Error constructors, realm-bound callable identity, shared rooted cross-realm heap values and eval in specified home realm. No fake second RegExp.prototype.

## Acceptance
Preserve accepted Round53 pinned gates: 34/34 Rust receiver+continuation+callback, 21/21 Metal metadata, 11/11 hybrid/no-AST, 5/5 native compiled kernels, zero lost Test262 passes among 1295 frozen cases. Round54 new tests and shared-source builds must be measured separately, with exact executable SHA256 and pass/fail/unverified counts. The real compiled Metal->VM transfer count is ZERO unless actual compiled native code emits complete state and the running VM resumes without host-effect replay. Constructed/synthetic states cannot satisfy that gate.

No dependencies added; no benchmark speedup claimed. See /mnt/sharedata/worktrack/agent3-round54-20261129 for R54 hashes/logs.

## Verified Round54 VM outcomes, pinned artifacts (2026-11-29)
- New and existing receiver tests (all from same freshly compiled VM lib-test executable): native-transfer receiver **15/15 PASS** (4 new GC/root receipt tests); prior continuations **18/18 PASS** and callbacks **5/5 PASS**. Total **38/38**. Pinned Rust test SHA256 **6c1d9b92e16a21fc1ab3e7f3ced13de0bd7fc882d02f968cdceae0d2a04167cc**.
- New general relational ToPrimitive Rust integration **15/15 PASS** (Symbol.toPrimitive, fallback, receivers/hints, exceptions, reentrancy, Proxy, BigInt/-0/NaN, Temporal.Instant). Pinned test SHA256 **a617e61114de2cc836bfb545bc0efb1a918191d1109a0ccac0cc2b27473fc427**.
- Round54 pinned VM CLI SHA256 **6fed460bc3ff1cf1f4e913b3467d432074b1f7cb8b31d38acdc31e71e54308f8**. Exact strict Test262 frozen **1,314/1,314 PASS**, zero fail/unverified, 1,312 prior passes retained plus two former Temporal.Instant relational cases recovered. Separate fresh strict relational **364/364 PASS**.
- Genuine cross-realm RegExp: **0 PASS / 18 UNVERIFIED**, missing host createRealm; neither Node vm.createContext oracle nor fake RegExp.prototype is counted.
- Same VM executable retained original Round53 frozen 1,295 Test262 cases: assignment 50 pass/0 fail/4 unverified; import attributes 34/4/6; module-code 690/6/501, overall **774 PASS / 10 FAIL / 511 UNVERIFIED**, zero previously passing scenarios lost.
- Same pin passed 11/11 no-AST hybrid isolation and five native compiled benchmark-kernel checksums; all five checksum outputs match Node.js with the same print() host shim. Wall-time medians under concurrent VPS compilation are diagnostic only; no stable speedup asserted.
- All accepted R53 frozen previous-binary tests rerun independently: 11 receiver + 18 cont + 5 callback + 21 LLVM metadata passed. Fresh Round54 LLVM metadata build is still queued and must not be claimed until measured.
- Actual live JX-Metal native-to-VM transfers: **0 certified**, V2 producer and physically unified GC/object ownership remain absent.
- Machine-readable evidence: /mnt/sharedata/worktrack/agent3-round54-20261129/round54-integration-evidence.json. Compiler and source may change concurrently; pinned binary hashes are authoritative.

## Final fresh LLVM metadata and acceptance checkpoint
- Fresh LLVM-enabled Metal continuation integration suite: **21/21 PASS, 0 FAIL** from pinned executable SHA256 **4db57803ab003a0fd60109a4ebd17254434d8379624ef6b18ad103188c8c937d**. Metadata/stub-only contract proof, NOT compiled Metal-to-JX-VM execution.
- Fresh Rust regression suites, across separately pinned builds: receiver+continuation+callbacks 38/38; general relational coercion 15/15; LLVM metadata 21/21; aggregate **74/74 PASS**.
- VM-only pinned SHA256 **6fed460bc3ff1cf1f4e913b3467d432074b1f7cb8b31d38acdc31e71e54308f8**; full 1314 frozen Test262 1314/1314; relational 364/364; original R53 1295 retained with 0 pass losses; genuine RegExp cross-realm 18 still UNVERIFIED. Hybrid isolation 11/11; compiled kernels and Node checksum comparisons 5/5.
- Actual native-to-VM transfers remain 0/0 certified and BLOCKED pending complete versioned producer + unified one-physical-heap + verified real compiled moving-GC roots. The VM receiver continues to fail closed with no script-entry replay. No false success claimed.
- Final machine-readable hashes/cases/timings: /mnt/sharedata/worktrack/agent3-round54-20261129/round54-integration-evidence.json. The repository is a concurrently modified workspace: pin executable SHA256, not moving source.
