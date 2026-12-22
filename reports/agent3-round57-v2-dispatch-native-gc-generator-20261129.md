# Agent 3 — Round 57: Live Metal V2 Dispatcher, Safe Native Roots and Genuine Generator Re-entry

## Accepted verified result (pinned R7 candidate)

- **25/25 actual LLVM machine execution tests**, including real production dispatcher routing, compiled native→VM V2 calls, physical ordinary object identity, moving nursery collection, exception/finally effect phases, a real VM guest Generator call, and **two native compiled generator-body segments on opposite sides of a true VM Yield**.
- **133/133 targeted Rust VM/GC/continuation unit tests** (including 3 new independent graph-pinning tests and 2 native/canonical wrong-handle checks).
- **21/21 LLVM Metal metadata tests**.
- **12/12 real cross-realm Rust tests** and **3/3 semantic property tests**.
- **194/194 distinct targeted tests** in total.
- Frozen strict Test262: **1,314/1,314 PASS**.
- Relational: **364/364 PASS**.
- RegExp with actual JX createRealm: **274/274 PASS**.
- Original 1,295 classification: **774 pass / 10 fail / 511 unverified**, zero transitions.
- Existing five numeric native kernels: **5/5 compiled-tier outputs matching Node**. Do not derive uncontended performance claims.

## Implementation

`src/backend/metal_dispatch.rs` now exposes `dispatch_verified_bytecode_v2` as a production-facing dispatch hook. The CLI's hybrid VM fallback can attempt this V2 path when bytecode admission proves safety, while `--tier=vm-only` is unchanged. There is no after-entry fallback, no replay and no separate JS object heap.

`src/backend/llvm/native_v2.rs` emits real executable x86-64 LLVM instructions and **actual FP-relative scalar/object-token machine spills**. The entry's native safepoint validates the physical stack slot and strong CanonicalRoot/GcHandle identity, then the receiver installs the exact continuation into the existing register VM.

`Interpreter::pin_native_gc_graph_for_safepoint` delegates reachability to the VM's **one canonical semantic tracer** (including dynamic out-of-line `Vec<Value>`, prototype, descriptor, generator, Promise and module edges), then pins every corresponding physically migrated GcHeap ordinary object before native nursery collection; all handles are released after. This is a safe conservative bridge, **not** a general native tracing layout or derived-pointer stackmap.

`MetalV2GeneratorSegments` creates a JIT executable for the proven generator-body scalar instruction before Yield and a separate native entry for the instruction after Yield. LLVM runs both. The same generator Frame and register values persist in `Interpreter::suspended_gens`; the V2 native call commits real machine-spill bytes after strict bytecode hash / function / PC / canonical root / physical-stack validation. The existing VM executes the actual Yield/Ret semantics. Repeated source entry and stale/native-effect replay are forbidden.

## Independent pinned evidence

- **Source manifest SHA-256:** `6a30909e74871ef00876a3ec2b81da41db22b8667018cd523d1e4bb8cb056253`.
- **JSON ledger:** `/mnt/sharedata/worktrack/agent3-round57-20261129/agent3-round57-production-evidence.json` (SHA-256 `d7e2b0cb65c951446110fe499b09779ca1d54a9e3fd40893d53bc7f3317779a2`).
- `production_cli` SHA-256: `d22833ce14e4f11af95821c8c4321c184cf676d640102570e5d838ef973a0f39`
- `actual_llvm_machine_test` SHA-256: `13da7ea51cdff827e7c43aca60978c9274dd6dd7961cb20e1229850941d8f469`
- `llvm_continuation_metadata_test` SHA-256: `bcac5f75b7bded779f910883f5bea87aaa87ff53394eab04b9ec7f0f9b8d1df9`
- `rust_unit_test` SHA-256: `798dba389bca3f3a8c2d4443bda880aaf1b6bf14cb05e609d4dc3728e35cf710`
- `realm_integration_test` SHA-256: `f325f9fb5d62826cff4674f0b673839f4829385fd2cdbed366db280589d36a92`
- `semantic_property_test` SHA-256: `7745f5ef099003fd7e9e0c5df04bc05974a2fd55cbfca1ccf029f91564fec84a`

## Unfinished production certification

1. General PC-SSA → JX-MSSA post-register-allocation V2 producer and normal Metal side exits remain to be implemented beyond the closed-world verified bytecode entry.
2. Full native independent traversal of JS dynamic `Vec<Value>` edges and complete GPR/FPR/base/derived pointer stackmaps are **not** complete; unsupported raw pointers fail closed.
3. General generator/async suspension across arbitrary JS effects, nested generator frames, cross-realm homes and native continuations is **not** complete. The current F test certifies **restricted scalar synchronous generator native re-entry only**.
4. Build and load from an unmodified all-agent live tree remains a separate production gate, since multiple agents edit the same files concurrently. This report uses an immutable isolated integrated-source snapshot.
5. Saved-register arithmetic across Yield and semantic compaction between native entries were added by a concurrent owner in a newer **R8 snapshot**. They require independent evidence before acceptance and are not included in R7 numbers.

No AST interpreter fallback, second heap, invented machine register location, or benchmark performance claim is used in the accepted evidence.

## Round 57 supplementary R9: real saved-register native arithmetic after Yield

The independent source-isolated `R9` test binary PASSED **28/28 real LLVM V2 tests**. This includes three new machine-code tests:

- `compiled_native_generator_arithmetic_consumes_register_saved_across_yield`: emits LLVM `add nsw i32` using `%saved_r0` loaded from the same parked guest Generator frame, correctly maintaining the JavaScript `next(v)` separation from saved local state; several integer cases passed.
- `compiled_native_generator_doubling_rejects_overflow_and_modified_saved_register`: declines unsafe signed-i32 JS widening and refuses an altered saved register before native effects.
- `compiled_generator_arithmetic_survives_semantic_moving_gc_between_native_entries`: actual VM semantic heap compaction relocates the parked generator between the first native entry and a second compiled addition; canonical identity and computed result survive.

R9 changed **only** `src/backend/llvm/native_v2.rs` and `tests/metal_v2_live.rs` relative to the fully gated R7 candidate. It did not incorporate partially reconciled concurrent Agent2 realm changes. R7 retains the **194/194 plus frozen Test262** full-gate certificate, and R9 is a separately pinned **28/28 live native proof**; do not mislabel R9 as independently full-Test262-certified.

- R9 source manifest SHA-256: `a69b5284dc1c61a587fb9bb162693fe6349cf3360c324859254e38cbad3d6d2e`.
- R9 real LLVM JIT test executable SHA-256: `a6e6698ff47ddb28e27b9f70187e2ff7414cf569bbcfa79caab33f732056984c`.
- Supplementary evidence: `/mnt/sharedata/worktrack/agent3-round57-20261129/r9-native-generator-saved-register-evidence.json` SHA-256 `f5dd21acc086bac3bc93cbf6ac1999a4d2d0d44de9f1e835220da33d24ad91bf`.

Full general PC-SSA/MSSA native side exits, arbitrary raw/base/derived machine-pointer stackmaps, native-independent dynamic `Vec<Value>` tracing, arbitrary async/generator stacks and multi-realm compiled function homes remain **OPEN**.
