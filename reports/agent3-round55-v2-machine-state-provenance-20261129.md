# Agent 3 — Round 55 V2 machine-provenance gate (2026-11-29 UTC)

## Scope and source
Existing register JX-VM V2 preflight only, `src/vm/native_transfer.rs`. No new bytecode VM, heap, GC root class, ABI layout, interpreter fallback, dependency or performance optimization. The older typed `Interpreter::install_native_vm_exit` receiver remains untouched.

This hardening follows accepted Round54 74/74 Rust suites, frozen VM-only Test262 1,314/1,314, relational 364/364 and original 1,295 classifications (774 pass, 10 fail, 511 unverified). These are historical frozen artifacts, **not** a claim that this new patch passed all gates.

Input source SHA256: `600c0af0b67005c4b5effeff162b69d533a4d3e8d82fbdf4809aed483578c2fe`.
Patched source SHA256: `00df3d872817f9439f527f8c935dd388bbc5d8918dbad4d7364e43a950a577e1`.
Bytecode, old receiver, Metal emitter and Agent1 physical owner unchanged by this patch.

## Correctness change
The pre-existing V2 `final_locations` map covers **only the top VM activation**. It previously admitted scalar caller frames and scalar pending-finally/guest/suspension state without proving where those values came from in the compiled machine state. This would allow an unsupported V2 producer to invent hidden state while satisfying an unrelated top-frame value map.

V2 now **rejects**:
- more than one activation; any pending-finally completion;
- non-default this/lexical environment, pending guest/reference/iterator/collection/reflect callbacks, arguments, constructor/super state;
- generator, async/Promise reaction, saved yield or exception-handler-entry fields lacking independent machine-value provenance;
- DWARF registers used as x86-64 frame/stack pointer (6,7) or AArch64 platform/frame/link registers (18,29,30), which cannot be treated as general payload registers in this FP-relative ABI.

These restrictions are deliberately temporary **V2 admission rules**, not removal of JS semantics from the existing typed receiver. Effectful calls completed before exit still resume after the effect if a fully supported scalar record is admitted; refusal is terminal and never restarts source. Rejected semantic `CanonicalRoot` receipts remain consumed by the existing VM root-release policy. Native `GcHandle` receipts remain owned by the producer.

Added two negative Rust tests: `round55_v2_rejects_unattested_scalar_caller_and_hidden_states` (four variants) and `round55_v2_rejects_reserved_machine_registers` (architecture-specific cases). At source-edit time tests are **not yet compiled**. Rustfmt syntax parsing succeeded; execution results require separate pinned build.

## Metal owner: exact unblock interface
The legacy `src/backend/llvm/gc.rs::JxTransferRecord` remains 56 bytes and currently calls unresolved `jx_deopt_transfer`. V2 admission requires a real compiled producer that extracts final post-register-allocation GPR and spill values and binds them to each ValueId and each VM frame, not a `RegClass`, placeholder stack offset, or forged Rust `NativeVmExit`.

For every native exit, provide signed/installed native variant identity and versioned exact module/bytecode/function identity; bytecode resume PC and pre/after-effect/throw/handler phase; real VM register Values and physical DWARF register/FP-relative slot locations; all caller frames; lexical/this/constructor; pending guest-call/reference/iterator/finally; exception, generator/async/Promise; realm/home-realm; completed observable effects; materialized object IDs; native GC roots with strong-handle ownership, relocation/derived pointer stackmaps and post-semantic-compaction rebind; lease/guard and code lifetime evidence.

A real `jx_deopt_transfer_v2` runtime callback and linker/loader attestation must consume actual machine state and call the *existing* VM receiver. The older C4 constant record cannot certify this. **Do not bypass these rejections** by fabricating empty hidden frames or by replaying from JavaScript entry.

## Acceptance
A–F scenarios (return, exactly-once callback, same object identity, forced moving native GC, exception/finally, generator/async suspension) remain **0 certified actual Metal→VM transfers** until executed compiled code produces V2 state and the existing receiver resumes. Synthetic Rust V2 tests are safety checks only. New pinned test results and source manifest to be appended after verification.

The unchanged 18 cross-realm RegExp tests remain unverified; nonzero `realm_id` is still rejected until Agent2 supplies one shared heap, home-realm-bound callable identity, per-realm intrinsics, cross-realm exception identity and working `$262.createRealm()` host integration.

## Integration evidence — pinned Round 55 unit-test executable

- A first isolated pre-physical-migration candidate built with source SHA `00df3d872817f9439f527f8c935dd388bbc5d8918dbad4d7364e43a950a577e1`; its V2 receiver suite returned **24 PASS / 1 FAIL**. The failure was the existing `round55_v2_rejected_object_with_valid_vm_receipt_releases_vm_root` checking an error-message substring, not an accepted object or leaked root. Both new provenance tests passed. This failed gate is not concealed.
- Corrected the rejected-state error text to explicitly name "object" while preserving fail-closed behavior. Concurrent source work also added exact IEEE-754 payload and physical FPR register tests; final live/frozen `src/vm/native_transfer.rs` SHA-256 `7a5fd3fce959f2e18f2d93d79ec7905aca04d3069e04a086709633f3a3339a4b`.
- A frozen integrated Round 55 test executable SHA-256 `025695ebe01058779e75bc6fb0934ac7e4e6e00aed47397fecb82e3784c442d4` passed **29/29 native V2/receiver** including the repaired assertion, **18/18 VM continuation**, **5/5 VM callback**, **16/16 MSSA continuation**, **10/10 MSSA frame metadata**, **7/7 Agent1 Round55 VM physical ordinary-object**, and **6/6 Agent1 Round54 native physical-object** tests. Sum **91/91** for these nonoverlapping filtered suites; logs at `/mnt/sharedata/worktrack/agent3-round55-20261129/ieee-transfer` and `r55-pinned-v2-combined-*.log`.
- Source-provenance **qualification**: the independent frozen-source runner's `source-pre.sha256` for `src/vm/native_transfer.rs` was `567a4f23...` and its `source-post.sha256` became `7a5fd3fc...` during the build, because the diagnostic text was corrected. Although the built executable includes the final diagnostic and all 91 filtered tests pass, this first build does **not** satisfy the stronger full-manifest before/after coherence gate. A fresh immutable complete-source rebuild is necessary before labeling full combined-source production acceptance. No unmeasured native throughput improvement is claimed.
- The independent snapshot is not identical to the earlier pre-migration baseline in 19 other source/test files. Never conflate passing filtered Rust suites with preservation of all strict Test262 1,314 or 1,295 cohort: those still require a freshly pinned VM executable and exact-ID replay. The prior Round54 Test262 results remain historical baselines only.
- **Compiled native Metal→VM transfers: 0 certified**. The C4 56-byte constant record/unbound `jx_deopt_transfer` blocker and V2 producer/physical-root/realm contract remain; synthetic V2 correctness does not certify actual Metal-generated runtime state.
