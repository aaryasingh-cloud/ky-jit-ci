# Agent 3 — Round 53: existing JX-VM native-exit receiver

Date: 2026-11-29 (UTC)
Repo: /root/extraction/dataset/data/ky-jit/ir
Owner: Agent 3 (VM frames, continuations, guest-call receiving side only).

## Mandatory architecture and unchanged invariants
Reviewed the full user-supplied FINAL(2).md (not present as a raw VPS file; read from Library), especially §§3, 4, 12, 13, 18, 19, plus the live VPS copies of FINAL.md, BASELINE.md, AGENTS.md, WORKTRACK.md and pc_ssa.md. Inspected the real Frame, interpreter dispatcher/exception handling, bytecode verifier, canonical heap/GC roots, MSSA ExitStateMap and LLVM transfer stub. Preserved the two paths, one verifier and canonical VM heap. No new VM, GC, object payload, reference AST execution, or SPP changes. Production native tier executes no new unsupported operation through this patch.

## Source and input/output contract
Add src/vm/native_transfer.rs; integrate via src/vm/mod.rs; attach checked install/resume entrypoints to the EXISTING Interpreter in src/vm/interpreter.rs.

Input: NativeVmExit containing:
- exact bytecode encoding version, full module BLAKE3 identity, function id;
- native exit StateId, bytecode PC, transfer phase and final ExitStateMap;
- complete ordered vector of the actual interpreter Frame objects, preserving this/constructor, captured lexical environment, pending getter/Proxy/iterator/collection callbacks, pending property-method reference, Promise and generator states, handler tables and exceptional completion;
- a per-frame pending completion stack (existing PendingUnwind representation);
- every C4 SSA live value and explicitly mapped VM destination register, actual materialized Value, finalized MachineLoc;
- canonical heap owner and moving-GC epoch, one strong CanonicalRoot receipt per distinct VM-visible root;
- already-materialized virtual allocation identity with original canonical ObjectRef, shape and fields;
- exact realm global identity; already-printed flag;
- outstanding guard and resource lease lists (currently must be empty: there is no valid native witness/lease release protocol yet).

Output: validated, installed real VM Frame stack with existing bytecode function/handler identity. The VM interpreter continues from the declared PC via exec(), never runs a source program again. Existing VM exception unwinder dispatches original thrown object. Receipts are released only after frame installation and exceptional-unwind ownership transfer. Moving GC uses Frame.gc_roots()/Frame.remap_refs() and the existing canonical heap. There are no new guest value allocators or duplicate object handles.

## Strict preflight and failure semantics
Receiver fails closed before changing interpreter state for:
- bytecode hash/version mismatch, invalid verified bytecode, missing/invalid function or PC;
- stack depth/finally mismatch; inconsistent handler table, lexical/frame state or registers;
- invalid effect phase or contradictory ExitKind; reexecuted/skipped callback origin;
- missing/ambiguous SSA-to-VM registers or unmaterialized live values;
- inaccurate final machine locations, out-of-bounds stack slot or FPR root location;
- GC-reference map missing any live pointer value;
- missing/foreign/stale/duplicate CanonicalRoot receipt or wrong heap owner/epoch;
- virtual-object identity/shape/fields mismatch;
- active leases, stale/unverified dependencies, wrong realm/global object;
- busy VM realm, active Promise jobs/generator native state or conflicting bytecode arena.

The receiver does NOT decode LLVM MachineLoc classes into real physical CPU values. It requires the actual Value snapshots from the Metal emitter and verifies consistency against the real Frame and C4 map. Without final concrete physical-register/stack slot extraction, this is only the VM receiving side, NOT a certified native StateMap reconstructor.

## State coverage
- function, version, PC, effect phase: checked.
- VM registers and machine-value mapping: validated.
- roots and moving GC: canonical heap receipts + real Frame roots, including caller frames, constructor/this, closure env, callbacks and pending method states.
- lexical scope and global realm: actual Frame.env and env_stack; global realm identity checked.
- property reference and pending guest calls: original Frame.pending_mcall, tpk_obj, pending_collection, pending_reflect, ret_promise, pending_iter_proto.
- exception/finally: original Frame.pending and PendingUnwind stack, routed into native VM unwinder; do not replay.
- IteratorClose, constructor/this, generator and async state: full Frame fields.
- virtual materialization: only already materialized, identity-checked objects; no speculative native object allocation.
- debugger state, native leases, native machine stack ownership, object proof witnesses: unsupported until backend supplies exact evidence; currently fail-closed for unresolved guards/leases.

## Metal owner: REQUIRED ABI V2 before real native→VM proof
1. Do not implement an unconditional dummy jx_deopt_transfer. The current src/backend/llvm/gc.rs::JxTransferRecord is 56 bytes and JxTransferValue is 24 bytes, containing only SSA ids, location category, PC, state id, phase and frame size. It omits bytecode hash/version, function id, VM register mapping/values, full Frame guest state, canonical heap identity/epoch, rooted handles, materialization, realm and lifetime leases.
2. Extend verified StateMap/exit producer with a versioned native→VM descriptor that carries these fields and C4 final machine locations. Record *actual physical register numbers*, stack slots and derived-base relocation, not only RegClass. Emit exact before/after/throw/catch phases and a safepoint/invalidation contract. Where not possible, refuse native entry BEFORE observable effects.
3. Validate stack-map locations in backend (src/backend/llvm/gc.rs currently invents Stack(0) for missing reg/stack and Constant(0) for absent const). Every GC reference must be a traceable GPR/stack root with relocation patch, not an invented constant or guessed slot. Source assembler must not permit unresolved record import to install.
4. Bridge canonical runtime::value::Heap and native owned GcHeap physically; Agent 1 confirmed separate backing heaps still exist. Do not cast native GcHandle into VM ObjectRef. Native object allocation/property calls must share the EXACT owner, identity and barrier semantics.
5. Implement an actual native return stub with precise register, caller/guest call, exception and GC state extraction. Handoff state must survive a native safepoint without bypassing rooted pointer fixup. Preserve world dependency and code lifetime.
6. Run real Metal code to native exit -> VM typed receiver; prove real native-entry and exact transfer markers. Tests must check object allocation/property/alias identity, getter/Proxy mutation once, throw/catch/finally, Promise/generator, forced moving GC, no repeated host effects. Do not score a synthetic typed receiver replay as Metal acceptance.
7. Keep src/bin/jx.rs explicit reference-only mode only. Mid-execution trap without complete state fails explicitly; no whole-program replay.

## Agent 2 guest-call interface required
Canonical semantic helpers should have an explicit result kind (returned Value / guest-raised Value / suspended callback with continuation id), ordered argument/receiver/constructor roots, before/after effect phase, and unchanged lexical environment and realm identity. Existing VM prepare_call/finish_call, ReflectContinuation, CollectionCallback, RetPromise and iterator close should be reused rather than duplicated. Backend must convey callback completion to original VM destination without repeating [[Get]], Proxy trap, iterator next, array callback, coercion, RegExp custom exec or Promise reaction. The full Frame already stores these pending states; producers must populate them.

## Agent 1 moving GC interface required
Native safepoints must report *final* GPR/stack root locations and derived pointers with base/offset; collector must atomically update live machine registers/slots on compaction. A scoped object ID is not a root. CanonicalRoot receipts protect values during native→VM transfer, but cannot replace native stack maps while code still executes. Until one physical object owner is certified and native registers are relocatable, object-heavy Metal variants cannot be accepted.

## Tests and evidence
Seven new internal regression tests under native_transfer::round53_tests in the new module:
- before-instruction real VM resume from exact PC;
- after-call effect-once boundary (synthetic Rust native guest callback — NOT Metal evidence);
- original exception thrown through the real handler;
- forced moving GC preserving alias identity across constructor/this/closure/getter callback refs;
- reject missing roots and false virtual-object materialization;
- reject wrong code version/hash, heap epoch, function, phase, live-state map, lease/guard state;
- reject omitted live values / missing register map.
These tests need fresh Cargo build/result, see /mnt/sharedata/worktrack/agent3-round53-native-receiver-20261129/cargo-r53-tests.log and cargo-check.log.

Previously frozen R6/R7 source, executable SHA-256 51161afc6240bb204a56c5fbeb8c9e7fa54a62295f094b60cf44bdc1cd58cfee and 3 Test262 cohort transition ledgers remain unchanged. This round does NOT claim any new Test262 passes or a performance speedup. Full Metal exit and post-effect GC acceptance is BLOCKED by producer/physical heap integration. No new dependencies.

## Exactly what is not certified
No actual compiled JX Metal instruction has yet emitted a complete native V2 StateMap and jumped through the receiving API. The Rust-native callback test is deliberately synthetic and does not satisfy native-tier proof. Full ECMAScript generic coverage, all async/suspension states, GC native root relocation and post-native exception transfer remain unverified on live Metal. Unsafe modes reject explicitly.

## Verified Round 53 test outcome (post-implementation)
- cargo check --offline --no-default-features --lib: PASS (new receiver integrated into existing VM crate).
- Frozen lib-test executable SHA256 d2091624828b5c30f9a28bf9bce1d58472959747e2e9f42bcf533fab71c9d229.
- Fresh receiver regression tests: 9/9 PASS (including forced moving GC and original thrown object).
- Existing continuation regression: 18/18 PASS on the same binary.
- Existing callback regression: 5/5 PASS on the same binary.
- Total receiver+continuation+callback: 32/32 PASS.
- Exact logs and source hash manifest: /mnt/sharedata/worktrack/agent3-round53-native-receiver-20261129/.
- Fresh default-feature Metal integration, fresh production executable Test262 and native kernel/performance gates are separate pending tests.
- **NO verified real JX-Metal native-to-VM transfer:** wire ABI, final machine roots and physical heap owner remain blocked by Metal / Agent 1.

## Incremental fail-closed hardening after first pinned test build
- Interpreter now records native_execution_observed **before** validating an exit envelope; public run() rejects a new script entry on that interpreter even when the exit record is rejected. This prevents default-entry replay after Metal already performed effects.
- An uncaught native exception or invalidated root receipt clears native_continuation_ready; it cannot be resumed again as though the original callback had never run.
- Added two new adversarial tests for uncaught native failure and invalid exit/replay refusal. Current source now contains 11 receiver tests. The earlier 9/9 passed in the pinned d2091624... unit binary; **11/11 must be freshly compiled before claiming success**.
- The first Round 53 production SHA256 2b8de993a126bae2d5505e65dacaf1d13ea952862ac846421c76c368a0d48bfd passed 11/11 hybrid-no-AST, all five compiled kernel checksums, and the 54+44+1,197 strict Test262 cohorts with zero pass losses. It was compiled BEFORE the additional replay guard; a new source-coherent executable verification remains required.
- Node.js comparison used an explicit print() shim to ensure benchmark host parity. Diagnostic wall medians on a concurrently loaded server, NOT stable throughput certification.
- Supplemental earlier Metal suite passed 21/21 but the fresh default-feature suite is distinct and remains pending; it does NOT prove a real native→VM transfer.

## Final Round 53 replay and state-machine evidence
- Two last source fixes: (a) uncaught exception after installation releases rooted handles and permanently refuses a second VM-resume attempt, (b) native_execution_observed is set BEFORE exit validation and public Interpreter::run refuses script-entry replay even if the native exit was malformed. Nested VM eval in run_with_env retains its existing internal path.
- Final **new receiver tests 11/11 passed**, existing continuation **18/18**, existing callback **5/5** on the same compiled lib-test executable SHA256 **5b2df5c03c734e6746d2e41b61da1965c920850c41c15855c78b679c5a95f868**. Overall 34/34 passes, no ignored.
- Fresh default LLVM-feature integration suite **tests/metal_continuation.rs 21/21 passed** (pinned test SHA256 **f17ac36e7191bc38f3628ae7a01a45b706d4b9ab2f635b470c4a91d63aa7335c**). Its tests prove metadata/wire stub and C4 checks, not a real running Metal→VM transfer.
- First pinned Round 53 production candidate SHA256 **2b8de993a126bae2d5505e65dacaf1d13ea952862ac846421c76c368a0d48bfd** passed all five native kernel checksums, 11/11 strict tier-isolation controls, and no pass losses in frozen Test262 assignment (50/0/4), attributes (34/4/6), module (690/6/501) cohorts. Important: candidate predates last two replay-hardening source changes and is NOT the final source-executable certification.
- Five JX vs Node.js kernel diagnostic medians (3 wall-clock runs per engine, Node with print shim) are in r53-kernel-node-comparison-corrected.json. Concurrent VPS compilation precludes stable throughput claims. Every Node checksum matched.
- Confirmed real Metal-to-VM transfers: **0**, because Metal owner has not supplied an executable V2 transfer record and Agent 1 still owns physical heap unification. Do not upgrade the 21/21 Metal metadata tests or 11 synthetic VM receiver tests to a real-native-transfer acceptance score.

## Final fully pinned integration evidence
- Production build: cargo build --offline --no-default-features --bin jx PASS. Frozen production executable SHA-256 **bbdaf6a2e018dabf38471f14053ece8fd4f6c5bafc2811f1d94c2f1767ee7d54**.
- On this final pinned executable: 11/11 hybrid/no-AST controls and 5/5 native compiled kernel checksums PASS; Node.js outputs also match on all five with equivalent print() host shim. Timing medians under live multi-agent load are diagnostic, NOT stable regressions/speedup evidence.
- Exact same pinned executable, unchanged frozen Test262 strict scorer: assignment 50 PASS/0 FAIL/4 UNVERIFIED of 54; import attributes 34/4/6 of 44; module-code 690/6/501 of 1197. Total 774 PASS/10 FAIL/511 UNVERIFIED of 1,295; **zero previously passing scenarios lost**, 8/8 tier evidence controls in each suite. No AST reference fallback scored.
- Source-level final Rust lib-test executable SHA256 **5b2df5c03c734e6746d2e41b61da1965c920850c41c15855c78b679c5a95f868**: native receiver 11/11, existing continuations 18/18, callbacks 5/5. Fresh LLVM-enabled Metal metadata suite 21/21 PASS.
- Exact evidence manifest: /mnt/sharedata/worktrack/agent3-round53-native-receiver-20261129/round53-final-evidence-manifest.json. Current shared source includes concurrent agent changes; artifact SHA is authoritative.
- **Not certified:** zero real compiled JX-Metal-to-VM transfers (native producer lacks V2 StateMap, complete callback/exception/GC physical roots and canonical unified heap). A synthetic native callback and a passing LLVM metadata suite are not substitutes. Fail closed if post-effect transfer data is absent; never replay the program.
