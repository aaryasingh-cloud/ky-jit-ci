# Agent 3 — Round 56: REAL compiled JX-Metal→JX-VM V2 scalar producer

**Verification timestamp (UTC):** 2026-11-29T12:56:35.370788+00:00

## Scope and source of truth

The first executable Metal V2 transfer is **implemented and independently tested**, not just an emitted C4 static metadata record. Only the **scalar, object-free, single-frame, primary-realm** subset is certified. The broader A–F suite remains incomplete; **scenario A and restricted B/E now have actual compiled evidence, C/D/F do not**.

The frozen source revision is:
- `/mnt/sharedata/worktrack/agent3-round56-20261129/real-metal-v2-r3b`
- Source manifest SHA-256: `59f9d289efb6da4ceeaa9d9128b83f0058e7dee148396743b7d94123ef5ed796` (956 source/test/bench/spec files verified before/after builds and execution; zero changes).
- Full machine-readable audit: `/mnt/sharedata/worktrack/agent3-round56-20261129/real-metal-v2-verified-evidence.json` SHA-256 `1c1516a278bf72047d9219d66b61ec4e0518b4d5b5c49802b353309c9585c7e0`.

Agent 3 source inputs in that revision:

- `src/backend/llvm/native_v2.rs`: `efbae5b437f674d606e29ec621a572686c502313231894d7b1c479c4873290d7`
- `src/backend/llvm/mod.rs`: `63fc11a84c127d536489982d7f27e03044bb10ed4b29689a6fb2dffb6ba375b5`
- `src/vm/interpreter.rs`: `c2c6feed1a51008716d76da9d212f127a2867b384b184de1210b7fb45d872bb9`
- `src/vm/native_transfer.rs`: `7a5fd3fce959f2e18f2d93d79ec7905aca04d3069e04a086709633f3a3339a4b`
- `src/vm/native_root_bridge.rs`: `b2dca0992e584592de124a9c31aea09046558001c66d98e125f8393fa2ad78e2`
- `src/vm/helpers.rs`: `309be7ac1038ee2522785355085386f584c0f5d1fa6c5c8e04ab43610aa5946d`
- `tests/metal_v2_live.rs`: `63286926bd18b3caa5539d2ddd2ce389f73c0acd0e0ba6596cc83f3d61528b56`

## Exact executable ABI and runtime behavior

**Producer:** `src/backend/llvm/native_v2.rs` in the existing Metal backend. The opt-in `MetalV2ScalarRegion::compile` validates the same register-bytecode `BytecodeModule` as the VM and **declines** all opcodes without a proven scalar no-root contract. LLVM generates a real x86_64 function with forced live, 8-byte-aligned stack locations and a retained frame pointer. For each defined VM register, the generated native instructions write actual runtime value bits and a pointer to the native spill. The live runtime callback `jx_v2_runtime_transfer` receives magic/version, exact module/function/PC, effect phase, throw source, authenticated compiler-input hash, the native frame pointer and each real spill address. It checks signed negative FP-relative offsets, nonoverlap, bit-exact runtime values, precise tags, one-to-one `ValueId→VM Reg` coverage and the exact callback/effect boundary **before calling the accepted existing receiver**.

**Receiver:** already accepted `Interpreter::install_native_vm_exit_v2` and `resume_installed_native_vm_exit`. The VM resumes the ORIGINAL bytecode at the recorded non-entry PC, not the script entry. Native execution is recorded before machine instructions so rejection after observable effects cannot silently restart the JS script. No AST execution, shadow heap or third interpreter. The earlier legacy 56-byte C4 record and its old `jx_deopt_transfer` symbol remain separate; this work does not falsely rename those artifacts V2.

**B, actual native→guest callback:** generated JIT machine code calls `jx_v2_guest_call`; the same `Interpreter` uses its existing `prepare_call` and register dispatch to execute a strictly certified zero-argument, exact-i32-return guest bytecode function. The actual return bits are stored in a native spill. The continuation reports `AfterCall(origin)`; exactly one callback and one transfer are checked. Call targets capable of hidden objects, unknown effects, constructors, Promise/suspension or foreign realms are rejected.

**E, native→VM exceptional completion:** compiled machine code exits at a proven `Throw` opcode with a bit-exact scalar thrown value and `NativeResumePhase::Throw`. The accepted JX-VM unwind/catch/finally machinery propagates and handles the original completion. Uncaught throws reject replay. This does not yet certify object-valued exceptions, nested frame unwinding or cross-realm errors.

**GC:** `Interpreter::pin_all_roots_before_native` uses the complete VM collector root census, including frames/closures/async/generators/realms/sidecars. The scalar compiled entry requires an EMPTY object root census and releases root receipts. Distinct semantic `CanonicalRoot` and physical `GcHandle` ownership is retained by the independently tested root bridge. No generated code may cast `ObjectRef` to `GcHandle`. Native object state and moving native collector participation are **not admitted in this pinned producer revision**.

**Hash scope:** `installed_artifact_hash` is BLAKE3 over verified installed LLVM **IR input**, and the callback checks the verified `BytecodeModule` BLAKE3. This is not a signed final machine-code/ELF artifact with a post-register-allocation DWARF register inventory; actual physical FP-relative stack slots are checked at execution time. Do not claim full AOT code-supply-chain certification.

## Fresh tests against the identical pinned source

| Category | Verified result |
|---|---|
| **Real JIT-compiled native→VM V2 cases** | **12/12 PASS** |
| VM V2 receiver, callbacks, continuation, MSSA, Agent1 physical heap, native context, GC, exceptions | **128/128 PASS** |
| Original LLVM continuation/stackmap metadata | **21/21 PASS** |
| Realms + canonical semantics dedicated Rust integration | **15/15 PASS** |
| **All distinct targeted Rust+LLVM tests** | **176/176 PASS** |
| Frozen strict VM Test262 (no AST fallback) | **1314/1314 PASS**, 1314 preserved from accepted Round56 |
| Relational strict VM Test262 | **364/364 PASS** |
| Genuine-host realm-aware RegExp Test262 | **274/274 PASS**, includes 18 cross-realm scenarios |
| Original 1295-case external cohort | **774 PASS / 10 FAIL / 511 UNVERIFIED**, classifications exactly unchanged |
| Five compiled numeric kernels checked against Node oracle | **5/5 PASS** |

The compiled 12 tests cover: native arithmetic and exact non-entry PC; signed arithmetic; NaN payload; negative zero; real native→JX guest call exactly once; native Throw→VM catch; native Throw→VM finally and outer catch; uncaught throw terminal behavior; stale bytecode hash rejection; out-of-proven-i32 range rejection; object root rejection; unproven guest function rejection.

**Distinct pinned executable SHA-256:**

- Actual compiled Metal V2 integration test binary: `0c1bf8a9ed335e24809b6a2ed0ee2348372a10417e00d250d45607b967fb7b11`.
- LLVM metadata test binary: `e3580f6a56619593de338c8a74e911965603603adab68d8a3fc7cb618be5ea28`.
- Rust VM/unit test binary: `ca73991d3b616733c870fc025956d0f10e11d39e3a85d2178cec1b96f27ba6ab`.
- Strict VM-only executable: `5a35ca3dbefe97fc3fbde6a08ea875f3415c328bd9e76d151cc4b30daa5e61a6`.

Individual test logs, Test262 scenarios/manifest, Node outputs, source checks, and machine evidence are all under `/mnt/sharedata/worktrack/agent3-round56-20261129`. The strict replay baseline was reconstructed ONLY from the separately accepted Round56 1314 PASS scenario rows to preserve scenario identities; this current source passed those same 1314. The older original 1295 baseline was preserved exactly, including its 511 unverified cases.

## What is NOT implemented or certified

- **C**: a compiled ordinary JavaScript object accessing the SAME native-GcHeap-backed dynamic `Vec<Value>` through the canonical VM object/property ABI, with live object references across V2. This pinned producer rejects object state. 
- **D**: moving native GC at an actual compiled safepoint with accurate *machine* live pointer stack map, base/interior relocation, and semantic alias rebind. Existing root-bridge GC tests are VM-side and not real compiled D.
- **F**: generator/async suspended frames, correct parked guest-call/iterator/Promise roots and resumed effects from compiled code.
- General B/E: unknown guest targets, reentrant accessors, host calls, object-valued throw/finally, full lexical/caller/constructor state, foreign RealmID/home-realm execution and verified exception identity.
- Final ABI: post-register allocation DWARF register snapshot for all optimizer-assigned GPR/FPR values, signed native AOT artifact with code-lifetime pin, full target ABI (AArch64 pending) and default production JX execution-tier admission. Legacy C4 backend path is still present.
- Native GcHeap does not independently trace VM ordinary object's owned out-of-line `Vec<Value>` property graph. It remains under the semantic VM collector; treating existing handles as full native tracing would be unsound.
- No controlled throughput/heap/RSS performance parity test for this new V2 path. Five compiled kernel checks are output/tier validation only; VPS concurrently loaded.

## Implementation note and owner contracts

**Owner:** Agent 3 implementing Metal V2 producer plus existing VM receiver bridge, in `src/backend/llvm/native_v2.rs`, `src/backend/llvm/mod.rs`, `src/vm/interpreter.rs`, `tests/metal_v2_live.rs`. Root bridge from prior Round56 kept. No new crate dependencies, no permanent IR or heap, no redesign of existing V2 receiver.

**Semantics/proofs:** verified original bytecode, exactly proven scalar instructions, i32 overflow exclusion, bytecode hash, `BeforeInstruction` / `AfterCall` / `Throw` state, unique native physical spill, exact value bits. Dynamic features without proven machine/GC semantics **decline**. Observable compiled effects are never replayed. The callback uses the original VM; saved object/realm/async scopes are explicitly *not* fabricated.

**Compatibility:** 176/176 Rust+Metal targeted; 1314/1314, 364/364, 274/274 strict VM; original 1295 unchanged, compiled kernels 5/5. No performance win or full A–F claim.

**Concurrent-source warning:** after pinning this verified source, newer edits to the live Metal producer were detected (new object/GC tags and paths). Those unpinned changes are not part of this checkpoint and were **not overwritten or certified**. Independently source-pin and execute any newer object/moving-GC variants before claiming C or D.

**Next acceptance gate:** keep accepted A/B/E scalar proof, then require real compiled C and D with Agent1's canonical physical root owner, and F with full suspended frames and stackmaps. Integrate only with a single frozen source and repeat these strict cohort checks.
