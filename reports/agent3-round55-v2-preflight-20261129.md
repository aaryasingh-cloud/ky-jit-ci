# Agent 3 — Round 55: V2 producer preflight and physical-root ownership (in progress)

Date: 2026-11-29 UTC. Existing register JX-VM. No replacement receiver and no third heap.

## Source and contract authority

Read FINAL(2).md §§3/4/12/13/18/19, BASELINE.md, AGENTS.md, WORKTRACK.md, pc_ssa.md, Agent3 R54 report, Agent1 PHYSICAL_OWNER_AND_METAL_ABI.md, Agent2 Round54 coercion/realm contract, and Metal's LLVM gc.rs/mssa continuation/source lowering. See the exact hashes in R55 evidence.

## Implemented VM-side seam (not compiled Metal certification)

- Added NativeV2ProducerEvidence and NativeV2Location in src/vm/native_transfer.rs. V2 evidence carries ABI version 2, authenticated installed native artifact hash receipt, bytecode hash, function id, exact VM PC/phase, logical SSA-to-final physical machine register/stack locations, GcHandle physical-root receipts and realm id.
- NativeV2ProducerEvidence::validate_for_vm checks complete physical location coverage against the existing C4 ExitStateMap (which only records register classes), concrete DWARF GPR bounds for x86_64/AArch64, frame-relative negative stack offsets in final frame size, no conflicting live occupants, exact artifact code/PC/effect identity, canonical physical GcHandle validation against the REAL native generational heap and single-realm gate.
- Added Interpreter::install_native_vm_exit_v2, a preflight method before the EXISTING Interpreter::install_native_vm_exit. On preflight rejection after native effects it refuses script-entry replay and releases submitted semantic CanonicalRoot receipts exactly once; it does NOT release physical GcHandles owned by the Metal/native producer. On safe scalar-only preflight it calls the current receiver unchanged.
- Object-bearing native V2 continuations currently fail-closed: VM Value::Object(ObjectRef(index)) still addresses the semantic indexed heap, whereas native physical GcHandle addresses GcHeap. The new gate rejects native reference roots, semantic rooted objects, GC-bearing machine values, hidden frame/closure/guest state, exceptions and materialized objects until one actual canonical physical owner + tagged Value boundary is available. There is no bitcast, fabricated root, synthesized materialization, duplicated payload or script-entry restart.
- Tests added under vm::native_transfer::round53_tests cover scalar continuation, synthetic exactly-once callback, wrong artifact/ABI/realm, invalid physical register/stack/coverage, rejected semantic roots release, native-GcHeap minor+major relocation and identity with owned handles retained after rejection, foreign/stale handle refusal, and object-valued exception rejection. A constructed V2 test is NOT native execution evidence.

## Producer requirements to Metal owner (BLOCKING)

Current src/backend/llvm/gc.rs still emits the 56-byte C4 JxTransferRecord static global and imports unresolved jx_deopt_transfer. Native location kind=Register currently uses RegClass number, NOT final hardware register number; offset defaults can fabricate 0. To enter the V2 bridge Metal must:

1. Emit actual finalized DWARF physical GPR IDs and frame-pointer-relative spill locations AFTER register allocation, never RegClass as physical register or Stack(0) for unknown.
2. Emit and authenticate versioned bytecode and module hash + function id, exact post-observable-effect PC and resume phase, and installed native artifact identity at runtime.
3. Decode every live native value from actual machine registers/spills to canonical semantic Values, with explicit SSA->VM Reg mapping. All defined state needs final locations and a validated C4 StateMap; no use of guessed Values or replay.
4. Capture complete caller/callee VM Frame stack, lexical env/this/constructor, guest callbacks, Proxy/accessor and iterator-close phases, exception/finally, generator/async/Promise and realm/host state from REAL executing compiled code.
5. Integrate one canonical native-GcHeap JS Value ownership with Agent1/2, including final base+derived pointer stack maps, root pinning on safepoints, actual copied/relocated roots, strong GcHandle handoff/release with explicit ownership semantics, shape/memory-barrier and materialized virtual identity. A semantic ObjectRef cannot be treated as a native GcHandle.
6. Implement linked runtime jx_deopt_transfer_v2 invocation. A generated LLVM call to an unresolved symbol or synthetic transfer test is not a native certification.
7. Provide actual compiled end-to-end A–F evidence (return, exactly-once callback, object identity, relocating GC, exception/finally, generator/async suspension) with native tier entry/completion. Interpreter, AST or pre-entry VM fallback cannot be counted.

## Realm dependency to Agent 2

The current runtime lacks per-realm intrinsic tables and guest-closure home realm identity. V2 currently rejects any nonzero realm ID; do not claim $262.createRealm or the 18 RegExp cross-realm cases until a shared-heap/realm-aware executable integration exists. Do not instantiate a second interpreter as fake realm.

## Certification policy

The receiver V2 preflight is VM-side defensive metadata validation, NOT an independently authenticated compiled-origin attestation. The code loader currently has no signed installed-artifact V2 producer output or executable callback. Even if constructed V2 records pass, native-to-VM execution count remains ZERO unless actual compiled Metal code supplies the completed state and VM resumes.

Prior Round54 baseline is accepted: 74/74 Rust, 1314/1314 strict VM Test262, 364/364 relational, 1295 frozen 774/10/511 classifications with 0 lost passes, 18 RegExp cross-realm still unverified, 11/11 no AST and 5/5 compiled kernels. Rebuild/replay only after source modifications, with exact hashes and no new performance claim.


## Agent 1 live Round55 physical-object migration update (observed after initial bridge)

The current Agent1 contract at reports/agent1-runtime-evidence/round55-physical-vm-ordinary/VM_PHYSICAL_OWNER_AND_METAL_ABI.md confirms a newer milestone than the Round54 owner snapshot: ordinary-shape VM HeapObject payloads now reside in the existing native generational GcHeap, with only a checked GcHandle in the semantic index table. That is ONE physical owner for the migrated ordinary-object family; nonordinary arrays/closures/env/buffers still use legacy semantic backing. The single Rust Vec<Value> stored in that record is not independently traced by native GC: the semantic VM collector remains responsible for its dynamic graph.

CRITICAL receiver lifetime contract: Heap::pin_physical_from_canonical_root(CanonicalRoot) reacquires a fresh native GcHandle for an ordinary object after resolving its checked semantic root. Native minor/major GcHeap collection preserves GcHandle aliases, but a VM semantic compaction reconstructs the native heap and INVALIDATES old physical GcHandles. Native continuation must keep CanonicalRoot through VM semantic collection and reacquire its post-compaction physical handle from the SAME VM heap before access. Do not compare a semantic index with a native pointer. The V2 scalar-only gate remains conservative until the two-stage root receipt + canonical Value decoding/rebinding is integrated with real compiled Metal execution. It does not reject because migrated ordinary objects have two payload owners; it rejects because guest dynamic Value+root ABI and cross-collector lifetime are not established.

Agent1 integrated lib builds overlap concurrent Agent2 realm edits; initial live build produced E0277 Send and later E0425 effective_effective_method. This is a source-coherence problem, not evidence that V2 isolated unit tests failed. Agent3 isolated build uses pinned pre-migration physical-owner source plus actual V2 receiver and Agent2 semantic/realm source as enumerated in SHA manifest. It is NOT proof that Agent1 newest physical-owner source passed those tests.

## Round55 pinned VM acceptance evidence (isolated pre-migration source)
- VM receiver tests: **23 passed, 0 failed** (15 Round54 + 8 added Round55); continuation 18 passed; callback 5 passed. Same pinned Rust test executable SHA256 **76dc8dbc5920058e5c7382a84e6216abdcc141646bb4e3ceedaadf4969d86ece**. These are constructed V2 preflights, not compiled Metal records.
- General resumable ToPrimitive: **15 passed, 0 failed**, pinned Rust integration test executable SHA256 **15df1d529fa0b2756a8fe006d66176b1df2087d88fd097682755f27c2650450d**. Aggregate 61 fresh verified Rust tests.
- VM taxonomy broader cohort on new and Round54 accepted binaries: **both 224 pass, 3 fail**, same exact three failures (eval syntax-error identity, generator return completion, async-gen destructured parameter). No additional pass loss.
- Accepted Round54 LLVM transfer metadata test executable SHA256 **4db57803ab003a0fd60109a4ebd17254434d8379624ef6b18ad103188c8c937d** rerun 21/21 PASS. This is old pinned metadata binary, no fresh R55 Metal producer and no V2 native execution. Prior compiled kernel checksum 5/5 and hybrid isolation 11/11 rerun on accepted Round54 VM CLI SHA256 **6fed460bc3ff1cf1f4e913b3467d432074b1f7cb8b31d38acdc31e71e54308f8**, not the R55 candidate.
- Source snapshot SHA256(manifest) **89ad868c829def623544e489cc324df0413159a1c057f04668400d9ef52576bb**, source at /mnt/sharedata/worktrack/agent3-round55-20261129/r55-isolated-r54-source. It contains Agent1 Round54 heap, NOT Agent1 latest Round55 VM ordinary physical-owner cutover; a fresh unified-source Rust test is still required.
- Round55 new pinned CLI binary and strict Test262 1314/364/1295 replays are unverified until isolated CLI build completes. Accepted Round54 original classified 1314/1314, 364/364, and 1295 (774 pass/10 fail/511 unverified) remain separate historical baselines. Do not claim fresh R55 full compatibility yet.
- Machine-readable evidence: /mnt/sharedata/worktrack/agent3-round55-20261129/round55-evidence-manifest.json; SHA256 7cdc3b1028482b5eac128d47c8b48a97a238e23dafcedef7c7d41aa014b3ae54 at report write time.
