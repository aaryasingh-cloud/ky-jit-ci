# Agent 3 — Round 56 integrated source root-bridge verification (2026-11-29 UTC)

## Scope and source integrity
This is an **independently pinned, real combined source snapshot**, not the old Round55 executable. Root bridge added to the existing JX-VM. The complete source snapshot was captured in `/mnt/sharedata/worktrack/agent3-round56-20261129/after-full-gc-census`; source-manifest SHA-256 **`e863026d6e34fea2b54f61f656f749077f325ad676f91bda257359c933abab62`**; drift checks before/after fresh builds and tests are zero. Production changes limited to Agent3 VM files:
- `src/vm/native_root_bridge.rs` SHA-256 `b2dca0992e584592de124a9c31aea09046558001c66d98e125f8393fa2ad78e2`
- `src/vm/interpreter.rs` SHA-256 `5c3fc904160fc07ac6b039d2e0ae2c221153e1e784ab876a0a5d43c63c1a5352`
- `src/vm/helpers.rs` SHA-256 `309be7ac1038ee2522785355085386f584c0f5d1fa6c5c8e04ab43610aa5946d`
- `src/vm/mod.rs` SHA-256 `67b1ae4ed521005f68de6e187b1240e78728a251054cdadff2b85b225b9052ff`

## Verified fresh results

| Gate | Result |
|---|---|
| New rooted native-entry/GC tests | **6/6 pass** |
| Agent2 real cross-realm native/host/GC integration | **12/12 pass** |
| Agent2 canonical property/ToPropertyKey integration | **3/3 pass** |
| Previously accepted targeted Rust tests | **120/120 pass** |
| Fresh Rust aggregate | **141/141 pass** (126 prior + 12 realm + 3 property) |
| LLVM-enabled Metal continuation metadata | **21/21 pass** |
| Unique targeted Rust + LLVM metadata | **162/162 pass** |
| Strict VM-only frozen Test262 | **1314/1314 pass**, 1312 retained + 2 recovered |
| Strict VM-only relational Test262 | **364/364 pass** |
| Genuine JX-host realm-aware RegExp | **274/274 pass** (includes earlier 18 cross-realm scenarios) |
| Original 1295 cohort | **774 pass / 10 fail / 511 unverified**; no classification drift |
| Compiled numeric kernels + Node oracle | **5/5 match**, compiled-tier witness; process timings diagnostic only |
| Certified *runtime-generated* compiled Metal→VM V2 transfers | **0** |
| Certified real A–F compiled transfer scenarios | **0** |

**Pinned VM-only CLI SHA256**: `48605af1ed137c1db034c1099f1211e726a6bf3d89037a3ea958e0e0ccb1d5dc`

**Pinned Rust libtest SHA256**: `b06187d97d3b763df6c68b524c76401742f88f79bff2257dff0ffdded381901d`

**Pinned realm integration test SHA256**: `94114fc44448d4c7720a8fc33f31db39a344d915e08df3d838895f0f7bbf2655`

**Pinned semantic property integration test SHA256**: `5a8dd11ed114f112acbe1e84decbd81a153476f3670bcb676de399d0cc69a4b1`

**Pinned LLVM Metal metadata test executable SHA256**: `da36cbe04d937fd982b0f786cbae7320cbcd882b6041bae97f98cad494ce6286`

The LLVM suite is metadata/stub-only, NOT a deployed V2 runtime machine snapshot.

## Implemented canonical native-entry root safety

- `NativeVmRootSet::pin_before_native` pins full Frame roots plus explicitly declared hidden Value state; the new `Interpreter::pin_all_roots_before_native` obtains the **same full root census** used by `collect_vm_heap` (frames, callbacks, parked generators, Promise jobs, modules, globals/foreign realm intrinsics, exceptions/finally and private roots).
- Semantic `CanonicalRoot` strong roots are mandatory for every JS object. The physically migrated ordinary family also obtains a distinct native `GcHandle`; legacy objects never cast indices to handles.
- Producer must report **exact** semantic and physical receipt pairs. Extra, missing, duplicate, stale, foreign or mismatched tokens reject with no fake state.
- Actual native nursery copying and VM semantic compaction are exercised. Canonical receipts keep out-of-line property `Value` references alive; semantic moving compaction invalidates old native handles and the new bridge obtains fresh physical aliases.
- `release` consumes the root set and releases owned receipts on success or refusal. No independent heap, no new interpreter, no fallback, and no optimized native fast path removed.

## Remaining P0 — independently verified limitations

**No actual compiled Metal V2 producer is installed.** The legacy LLVM `JxTransferRecord` is a constant 56-byte C4 metadata artifact and `jx_deopt_transfer` is not an implemented runtime V2 machine-state callback. No normal compiled path currently emits a post-LLVM-register-allocation snapshot with executed `Value` bits, physical stackmap, full frame and roots. Nothing here fabricates executed state or restarts script after completed effects.

Object-bearing, nested guest, async/generator, foreign realm and finally transfer state **must keep failing closed** until the real Metal producer proves their machine provenance. Native GcHeap still does not independently scan out-of-line `Vec<Value>`, which remains under canonical VM semantic traversal. General guest-function home-realm activation and exact realm restoration remain uncertified.

See `reports/agent3-round56-metal-owner-producer-gate-20261129.md` for exact Metal owner interface and genuine compiled A–F acceptance. Owner does not have a completed runtime producer at this checkpoint.

**No performance gain or speed parity claimed:** kernel outputs certified, but VPS wall times were sampled once under concurrent compiler load. Allocation-root census has no proven native steady-state overhead metric until an actual compiled V2 call site exists.

Agent2 dedicated realm and semantic-property tests also ran against this exact integrated source snapshot: **12/12 + 3/3 PASS**; source manifests matched before/after.

Evidence JSON: `/mnt/sharedata/worktrack/agent3-round56-20261129/round56-integrated-evidence.json`.
