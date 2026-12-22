# Agent 3 — Round 55: Metal V2 native-to-VM producer/receiver integration contract

Date 2026-11-29 UTC. **Coordination document for Metal owner, Agent 1 and Agent 2.** Existing JX-VM receiver is `src/vm/native_transfer.rs`; installation remains `Interpreter::{install_native_vm_exit_v2, install_native_vm_exit, resume_installed_native_vm_exit}`. Do not add another interpreter or replay any observable effect. This document does **not** certify live compiled Metal-to-VM transfers.

## Binary incompatibility requiring Metal owner action

The currently compiled LLVM exit emitter in `src/backend/llvm/gc.rs` declares a 56-byte C4 `JxTransferRecord`, with arrays of `JxTransferValue`, plus `jx_deopt_transfer`. This record lacks bytecode/module identity, function and actual value snapshots, full activation/guest/realm state and native roots. The current LLVM lowering does not import an implemented, authenticated `jx_deopt_transfer_v2` and does not extract a post-register-allocation machine snapshot. **The C4 record may remain metadata but may not be relabeled V2 or certified as a continuation.**

The VM already accepts a checked, typed `NativeVmExit` and the separately checked `NativeV2ProducerEvidence`. Their construction by a Rust unit test is **not** proof that Metal machine code executed. The final V2 wire format must be designed with the Metal owner and decoded into those existing types; no new VM receiver.

## Producer obligations — each field is mandatory or fail-closed

1. **Header and artifact identity**: magic, byte order, target CPU/ABI, version=2, header/record/array sizes and bounds, live compiled native artifact hash and installed authenticated artifact identity, exact verified `BytecodeModule::encode()` BLAKE3 hash, bytecode version and code/metadata lifetime pin. Reject stale variants or code install/manifest mismatch.
2. **Execution provenance**: a compiler-emitted exit site ID + native instruction PC/compiled variant/function ID, enclosing logical VM function ID and complete activation stack. A Rust caller must not be able to fabricate compiled provenance by populating only a struct.
3. **PC and exactly-once effect phase**: bytecode resume `Pc`; `BeforeInstruction` or `AfterCall { origin }` with completed call destination populated, or `Throw { origin, original thrown Value }`, or `HandlerEntry`. Record observable callback/host-effect completion and exact continuation target; never replay call/print/Proxy/getter/iterator from its entry.
4. **Final machine-to-VM mapping**: for every live VM activation and logical register, actual runtime `Value` plus `ValueId`/`Reg` mapping, physical **DWARF** GPR/FPR numbers or signed frame-pointer spill offsets captured after LLVM allocation; no `RegClass` substituted as a physical register, no invented `Stack(0)`, no unverified constants, no skipped live register.
5. **Exact value bits**: preserve variant and floating-point bit patterns, in particular both signs of zero, NaN bits, undefined versus null, UTF-16 lone surrogates and symbols. Do not compare native snapshots using Rust `f64::PartialEq`. Receiver now requires bit-accurate representation.
6. **GC ownership and safepoints**: single real physical owner and isolate binding, semantic `CanonicalRoot` receipt and `GcHandle` receipt **as different non-interchangeable tokens**, complete roots in registers, spill slots, lexical closures, exception/finally, suspended frames, module/promise/iterator state. Include heap/epoch and native GC relocation map with derived/base pointer adjustments. Explicit ownership transfer or producer-retained release on rejection; no guessing or duplicate receipt release.
7. **Agent 1 moving-GC rebind boundary**: VM ordinary objects are now physically allocated inside GcHeap through a VM index-to-GcHandle table, but other JS families are legacy. VM semantic compaction rebuilds that GcHeap and invalidates previous physical aliases; a semantic CanonicalRoot must remain valid, then `Heap::pin_physical_from_canonical_root` obtains a **new** physical handle. Old aliases must be released only through the original owner, not cast or borrowed after compaction. Dynamic JS `Value` property fields are still out-of-line and not natively traced.
8. **Full hidden VM state**: lexical environment/captured closures and environment stacks; original `this`, constructor/new.target/super; pending guest, property/key conversion, Proxy/Reflect and iterator close; caller frames/args; pending normal/abrupt/finally completions, original thrown values; generator/async/Promise job state; materialized virtual object stable identity, shape and exact fields.
9. **Realms**: every activation's executing RealmID, each callable's home RealmID, global/intrinsic identity and cross-realm exception realm; `$262.createRealm` needs real VM host semantics with one heap, not a second interpreter. Agent 2 now has a partial per-realm semantic implementation but cross-tier native contract is unverified.
10. **Dependency and guard state**: guard-witness disposition, enforced lease-release/checks, callback-return invalidators, verified region/world compatibility and code lifetime; unresolved guards/leases cause rejection.

## Current conservative receiver admission

`NativeV2ProducerEvidence::validate_for_vm` presently admits *only single-frame, scalar-only, no hidden pending state, primary realm* transfers with fully checked physical location coverage. It rejects objects, native handles, nonzero RealmID, caller/finally, hidden callback/lexical/constructor/async/generator state because the producer does not yet prove their machine provenance or provide a tagged dynamic JS value/root ABI. These intentional restrictions must be removed **only when the producer demonstrates those fields and moving-GC ownership**; do not fill omitted arrays with fabricated defaults to make tests pass.

The already existing typed receiver can restore multi-activation guest, finally, throw and generator state in synthetic tests, but **cannot certify** the native producer of those fields. Wrong or incomplete V2 data consumes valid submitted VM-semantic roots once, preserves producer-owned physical roots, marks native effects observed and prohibits script-entry replay.

## Certification matrix (must run real compiled machine code)

A. **Return**: compiled instructions mutate scalar state, make a genuine exit, receiver resumes at exact bytecode PC; compare result and observable trace.
B. **Exactly-once callback**: compiled call increments a counter, native exits after effect; VM must return without re-invoking callback. Wrong phase must fail closed.
C. **Canonical identity**: allocate in the one physical heap, pass same object through compiled+VM, strict identity and property semantics; root aliases properly released.
D. **Moving GC**: force relocating native nursery and old-gen GC at actual compiled safepoint, followed by semantic-GC rebind where applicable; native stackmap/derived refs and VM frames remain valid.
E. **Exception**: compiled throw preserves original object/value and catch/finally ordering without executing throwing operation a second time.
F. **Suspension**: compiled generator/async suspend/return/throw resumes with all lexical, iterator and Promise references.
No scenario may be counted with only synthetic `NativeVmExit` construction, metadata-only LLVM tests, AST fallback or script restart. Required independent controls: frozen strict VM Test262 1314/1314, relational 364/364, original 1295 cases with 511 unverified preserved until actually recovered; backend compiled kernel checksums and performance gates.

## Agent 3 local correctness patch and evidence status

On live `src/vm/native_transfer.rs`, Agent 3 added `same_transfer_value` for exact bitwise Float/Number and iterative bound-receiver values; uses it for actual register vs decoded machine state, coincident machine locations, materialization state, realm-global values and V2 after-throw phase. Added three synthetic Rust tests for NaN payload/-0 preservation, false-equality rejection, and NaN exception phase. Initial source SHA256 `00df3d872817f9439f527f8c935dd388bbc5d8918dbad4d7364e43a950a577e1`; edited source SHA256 `69cd7639a20f996c667f67cf75a50a1bbf0e4a8f175a8821a1e589dfcf5245c5`; rustfmt parser PASS. Fresh Cargo build, Test262, native kernels and performance comparison **not yet certified at writing**; source is live under concurrent agents.

No dependencies, new heap, new receiver or unrequested Metal changes. Actual runtime-generated V2 transfers = **ZERO certified**.

## Addendum — physical floating-point register bank, Round 55 VM-side patch

The preflight now also permits a finalized **floating-point** machine register for a genuine scalar `Value::Float`/`Value::Number` (no object roots), with its architecture's checked DWARF bank: x86-64 XMM0..XMM15 = registers 17..32; AArch64 V0..V31 = 64..95. It refuses an FPR logical value mapped to a GPR number, and keeps all missing-value rejection and existing GC restrictions. The Metal producer MUST still emit the real final register number after allocation; this is only VM-side admission. One additional synthetic test checks a bit-accurate NaN return through that bank and wrong-bank rejection.

Final patch SHA256 as of this addendum: `567a4f2237c43206b6135bd40aee80d0852dd27de53b7f496e068e17c4a4546e`. Four total newly added targeted synthetic tests. Syntax parse PASS; fresh compiled gate still pending at addendum time.
