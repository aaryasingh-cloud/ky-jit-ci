# JX-Metal — LLVM Native Tier

**Status:** working for selected JavaScript functions and verified native kernels; **not** a
general-purpose, fully transparent JavaScript JIT yet.

**Scope:** this README describes the JX-Metal native execution tier, including its boundary
with JX-VM, the LLVM implementation, the independently checked PC-SSA/SPP/UDDP path,
and the remaining engineering work. It is an architecture/status guide, **not** proof
that every capability below is implemented or performance-qualified.

**Snapshot:** 2026-12-09. Revalidate against source and frozen test results before
changing any status to “complete.” The controlling specification is
`/home/azureuser/dataset/BASELINE.md` (equivalently
`/root/extraction/dataset/BASELINE.md`), followed by repository `AGENTS.md`.

> **Terminology:** JX-Metal is a CPU native-code tier using LLVM, **not** the Apple
> Metal GPU API. “Supports” means only the explicitly admitted forms, not all
> JavaScript syntax with the same surface appearance.

## 1. Architecture and execution boundary

```text
JavaScript source
    |
    v
Parser / verified bytecode  --------------------> JX-VM (canonical execution)
    |                                                |          ^
    | selected supported units + profiling           |          |
    v                                                |          |
PC-SSA (effects, facts, aliases, guards)             |          |
    |                                                |          |
Independent optimization and proof verification      |          |
    |                                                 \         |
SPP / UDDP where mathematically applicable             |        |
    |                                                   |       |
JX-MSSA + logical StateMap / continuation contract       |      |
    |                                                     |     |
LLVM IR -> native code + target-specific ABI/stack maps   |     |
    |                                                     |     |
Guarded native entry <------------------------------------+     |
    |                                                           |
Native execution -> checked exits, callbacks, exceptions ------+
                     exact VM state reconstruction
```

JX has **one** semantic runtime: canonical values, heap/object identity, realm
bindings, roots/GC, exception state and host interfaces must agree between
bytecode and native code. The VM must remain the correct path when Metal
declines compilation, a guard fails, a version is stale or compilation is
unprofitable. Never replay a side-effecting operation after a native exit.

Do not confuse existing *function-entry tier dispatch* and restricted verified
continuations with **general on-stack replacement (OSR)**. The latter is a
future expansion requiring an exact inverse machine-to-logical-state mapping.

## 2. Key source locations

| Area | Source |
| --- | --- |
| Metal dispatch and runtime helper ABI | `../metal_dispatch.rs` |
| LLVM MSSA lowering and stack management | `builder.rs`, `native_v2.rs` |
| LLVM pass policy and emit gating | `pipeline.rs` |
| LLVM GC/stack map facilities | `gc.rs` |
| Native objects, ELF emission, debug | `emit.rs`, `debug.rs` |
| Restricted proof-gated AVX2 fill-pairs kernel | `spp_fill_pairs.rs` |
| Shared machine-level state/continuation | `../mssa.rs`, `../mssa/` |
| PC-SSA and proofs | `../../ir/pcssa/`, `../../verify/` |
| SPP stage and verified footprint producer | `../../opt/pipeline.rs`, `../../verify/spp.rs` |
| Affine proof, checker, runtime backing lease | `../../opt/spp_affine_math.rs`, `../../opt/spp_proof_packet.rs`, `../../opt/spp_runtime_gate.rs` |
| VM/native affine admission | `../../vm/spp_affine_native.rs`, `../../vm/spp_fill_pairs_entry.rs` |
| VM bytecode, frames and continuations | `../../vm/` |
| Alternative Cranelift backend | `../cranelift/` |
| Legacy x86-64 SPP executor (a *different* path) | `../x86_64.rs`, `../../spp_bridge.rs` |

The fixed `spp_fill_pairs.rs` LLVM kernel has a deliberately restricted
contract: verified effect-free stores, prevalidated integer arguments,
independently replayed proof and an exclusive live backing lease. Its own
header expressly states that it is **not general JavaScript/PC-SSA dispatch**;
it may not perform guest callbacks, allocation, exceptions, deoptimization
or GC safepoints inside that native region.

## 3. Implemented / demonstrated vs incomplete

| Capability | Status as of snapshot | Boundary |
| --- | --- | --- |
| LLVM native emission and supported scalar/recursive functions | **Demonstrated** | Fibonacci and selected numeric kernels; not arbitrary JS. |
| VM -> native function entry | **Implemented for admitted functions** | Strict fallback required for unsupported semantics. |
| Native -> VM continuation | **Verified on selected paths** | General guard exits, callback re-entry and OSR require additional cases. |
| One runtime / canonical object identity | **Partially integrated and regression-tested** | Not every object/allocation/helper path is natively supported. |
| Moving-GC roots and transfer | **Targeted gates exist** | All native live references must remain correct across safepoints. |
| Affine typed-array/int32 access | **Restricted source-entry paths demonstrated** | Independent proof, exact range checks, leases; not general arrays. |
| Multidimensional affine patterns | **Selected patterns demonstrated** | Not arbitrary matrix/stencil kernels. |
| LLVM and Cranelift backends | **Both present** | Different admission, debug, artifact and optimization coverage. |
| Native AOT artifacts | **Demonstrated on supported kernels** | Portable verified bytecode and ABI compatibility still mandatory. |
| PC-SSA/SPP/UDDP proof infrastructure | **Implemented in source and targeted tests** | Proof admission is not itself a measured SIMD speedup. |
| General native object, proxy, getter, closure semantics | **Incomplete** | Preserve receiver, realms, effects, exceptions and invalidations. |
| Full general OSR into hot running loops | **Incomplete** | Requires safe entry states, stack maps and profitability. |
| General native inlining and dynamic deopt | **Incomplete** | Need full StateMaps, effects and root/lifetime verification. |
| Profitable automatic SIMD + multicore Metal scheduling | **Incomplete** | Must establish whole-program gains and bounded code size. |
| Reusable compiled kernel/proof cache across all shapes | **Partial / in progress** | Key reusable theorem separately from runtime bindings. |

A test matrix admission ratio is **not a percentage of JavaScript supported**.
For example, an earlier focused Metal certification reported **47 admitted / 60**
native cases with no reported output mismatches; its workload selection and
frozen binary are essential context. It does not imply 78% of JS is native-ready.

## 4. Measured performance (narrow evidence, not a global speed claim)

For the existing `fib(30)` fixture, on one pinned CPU core, the recorded
**retired-instruction** counts were:

| Engine | Retired instructions |
| --- | ---: |
| JX strict bytecode VM | 19.84 billion |
| Node/V8 `--jitless` | 1.02 billion |
| Node/V8 optimized JIT | ~290 million |
| JX Metal-only | **126 million** |
| JX hybrid | **125 million** |

All reported output **832040**; the JX native runs reported
`JX-TIER: compiled`. Renamed functions and `fib(28)` / `fib(31)` were
also reported as correctly admitted. These results demonstrate strong
native **instruction efficiency** for this particular scalar recursive
workload. They do **not** prove superiority in wall time, compilation
overhead, cache behavior or general JS. Metal-only may reject unsupported
stateful programs while hybrid uses the VM.

Measure separately: warm execution, cold-to-result, LLVM compile time,
cycles and IPC, instructions, branches/misses, cache misses, allocations,
PSS/RSS, native code bytes, guard/exit counts and correctness traces.

## 5. The two different SPP executors

**Do not merge these into one status claim.**

### A. Legacy x86-64 SPP (existing executor)

The `spp_bridge` / legacy x86-64 path has generated SIMD and scalar-clone
bodies for some array kernels. `JX_SPP_OFF` controls that path; historically
unset means enabled. On **small, run-once** 2K–4K-element kernels an earlier
pinned-core release experiment measured **higher whole-task time with
SPP enabled**, often because compile and setup costs were not amortized.
A 4096-element `s4` clone produced ~16.78 MB of emitted code. Those outcomes
must not be described as net wins.

### B. PC-SSA / Metal SPP pipeline (new proof-gated stage)

`src/opt/pipeline.rs` defines `JX_SPP_PIPELINE`. At the snapshot, this
stage is **default OFF and fail-closed**: if independent checks refuse a
transform, retain scalar/generic execution.

The footprint path now has a producer and independent verification:
`derive_region_footprints` -> `run_spp_adapter_with_footprints`.
This can justify safe reordered accesses when coarse location analysis
would refuse, but does **not** imply that a new native schedule has been
emitted or that any end-to-end acceleration occurred.

In the December 6 SPP graduation measurement, enabling this newer stage
admitted **no additional useful native SPP transforms** on its tested
corpus. Keep the feature gated until a named real source workload shows
a correct, reproducible **whole-task speedup**, accounting for proof and
compilation overhead, output size, guard exits and runtime setup.

### P15: cached theorem vs per-execution binding

The active P15 design targets redundant independent `m0-check` executions.
Previous repeated affine calls could recheck once per changed buffer or
trip count. The intended separation is:

- Cache **symbolic, independently verified dependence statements** by
  mathematical shape, checker-content identity and versioned schemas.
- On **every call**, recheck concrete trip counts, lengths, aliases,
  backing identity, live GC epoch/lease, permissions and exact byte bounds.
- Verify subdomain monotonicity rather than simply omitting runtime
  parameters from the proof key.
- A cache hit must **never** launder invalid evidence or bypass side-effect,
  GC, detachment, callback or exception checks.

A proposed 4-to-1 checker-invocation reduction is a **target** until the
post-change focused and full gates pass. P15 was being edited at the
snapshot, so do not label its final performance as verified.

## 6. Remaining work, in dependency order

### P0: semantic and safety obligations (before broader native admission)

1. **Exact StateMaps and inverse reconstruction** for every deopt,
   exception, callback return, native transition and eventual OSR entry.
   Restore registers, lexical environments, receiver, operand stack,
   exception/finally state and logical PC precisely.
2. **GC and ownership correctness:** rooted handles across moving GC,
   precise safepoints, leases/exclusive borrows, epoch/view-detachment
   revalidation, no stale raw pointers, no skipped barriers.
3. **Native stack safety:** safe LLVM allocas, stack limits, helper-call
   ABI and correct stack map coverage. Do not silently enlarge stacks.
4. **Real JavaScript effects:** TDZ, signed zero/NaN, conversions,
   getters, proxies, nested calls, mutation, exceptions and effect order.
   Deopt must not reexecute an already-observable operation.
5. **Build/time-limited admission** with a deterministic fallback.
   Reject unsupported proofs, shapes, loops or target CPUs without
   executing partially checked machine code.

### P1: widen native semantics, deliberately

6. Guarded direct native calls and sound tiny-function inlining, with
   exact arguments, `this`, closures/realm bindings, recursion and
   return/throw semantics.
7. Shape-specialized own-data property loads/stores, typed arrays and
   selected built-ins; inherited accessors, proxies, invalidated shapes
   and unproven aliases fall back.
8. Native allocations/objects and arrays through the **shared heap**,
   not a second independently managed object representation.
9. Verified continuation for more bytecode instruction forms, nested
   calls, higher-order functions and exception regions.

### P2: close the VM / Metal tiering gap

10. Use VM entry/backedge feedback to choose profitable native functions.
    Hotness is a signal, **not** proof of profitable native execution.
11. Add general OSR only for explicitly reconstructable loop headers;
    retain function-entry compilation until exit maps and live roots
    satisfy the admission gate.
12. Cache compiled code with source/bytecode identity, consumed proof
    hashes, CPU features, runtime/GC/frame ABI and invalidation epochs.
    Recheck live guards on *every* reuse.
13. Measure compilation break-even, negative-admission caching,
    deoptimization rate, cold start and code-size growth.

### P3: make SPP profitable (rather than merely provable)

14. Generalized affine access/alias extraction, offsets, strides,
    dimensions, bounds and memory effects from **real JS source**.
15. P15/P7–P12 proof and machine-code caching while preserving checker
    independence and runtime leases.
16. Only then add a cost model for scalar vs SIMD vs multicore:
    trip count, per-element work, transfer/scheduling overhead,
    target CPU, vector width, alias legality and available cores.
17. Verify generated scalar tails, overlap, exceptional cases,
    odd lengths and actual runtime speed. Do not default-enable SPP
    merely because the dependence checker admits a transform.
18. Extend from simple fill/map loops toward matrix kernels, reductions,
    stencils and nested loops only with valid dependence, ordering and
    numerical contracts.

### P4: productionization

19. Reproducible AOT artifacts, versioned manifests, ABI fingerprints,
    independent validation, no unresolved debug/runtime dependencies.
20. Two-architecture tests, sustained application corpus, PSS/latency
    regression gates, crash/fuzzer/Test262 parity and native-on/off A/B.
21. Keep source/manifest/binary hashes and reliable sign-off logs;
    do not confuse old frozen-binary gates with current unverified main.

## 7. Intended workload coverage (roadmap, NOT current guarantees)

| Workload | Intended optimization |
| --- | --- |
| Recursive numeric JS | Direct native calls, inlining, reduced ABI/frame overhead |
| Hot functions / loops | VM feedback -> profitable native compilation and OSR |
| Numeric typed arrays | Checked backing leases and SIMD vector loops |
| Large independent loops | SPP-checked multicore execution |
| Matrix/stencil kernels | Generalized multidimensional dependence proofs |
| Dynamic object-heavy code | Guarded shapes, native property ops and safe exits |
| Closures and higher-order callbacks | Guarded native inlining + exact environments |
| Complex arrays and built-ins | Specialized native loop patterns and generic fallback |
| Async/generator/exception-heavy code | Precise suspension, return, throw and state transfer |
| Browser JS / AOT packages | Shared GC/runtime, per-unit artifacts, low startup cost |

Never infer that a syntactic feature is supported by native execution
solely because it succeeds in **hybrid** mode: that success may be a
correct VM fallback.

## 8. Acceptance and correctness gates

Before any Metal change is promoted:

- **Source identity:** record main commit, modified files, toolchain,
  flags, target CPU, frozen binary SHA-256 and input fixture hashes.
- **Exact semantics:** matched Node/VM output, exception/effect traces,
  receiver/realm behavior, GC stress and re-entrant callback tests.
- **No regressions:** targeted LLVM, Metal continuation/GC, verifier
  and Test262 scenario parity; explicitly distinguish pass, fail,
  unsupported-host, timeout, and “unverified”.
- **Native admission:** prove native execution actually happened;
  a correct hybrid output alone is insufficient.
- **A/B performance:** repeated, pinned-core, matched release builds
  including compilation/proof costs and complete workload duration.
- **Fallback:** unsupported semantics and failed proof/guards return
  to the correct VM path. Never claim fallback equals native coverage.
- **Freeze rule:** precise semantic contract + owner + independent
  correctness check + measurable benefit + defined fallback are
  mandatory for new features; otherwise keep experimental/default OFF.

The five canonical kernel checksums in previous reports are:
`fib=832040`, `mandelbrot=97350000`, `spectral=0`,
`fannkuch=-29539`, `nbody=-5902`. They are *necessary focused
checks*, not sufficient evidence of general JS conformance.

## 9. Evidence and status source files

These are **historical evidence**, not automatically current-main results:

- `/mnt/kyvelix-builds/jx-native-rootcause-audit-20261209/ROOT_CAUSE_MASTER_AUDIT.md`
  — native bottlenecks, P13–P23 proposal, checksums and proof costs.
- `/mnt/kyvelix-builds/jx-unified-20261209/runtime-gates.log`
  — frozen cross-binary outcome parity; `902/902` means 902
  **matched outcomes**, **not** 902 Test262 conformance passes.
- `/tmp/opencode/spp-grad/REPORT.md`
  — December 6 SPP graduation, default-off verdict and compile costs.
- `/tmp/opencode/writer-sppfp/STATUS.md`
  — DORADD verified footprints, SPP verifier and fixture correction.
- `/tmp/opencode/writer-p15/STATUS.md`
  — P15 proof key/lease design and its *in-progress* gate.
- `/tmp/opencode/COORDINATION_2026-12-09.md`
  — handoff status; always compare to current Git HEAD.
- `/tmp/opencode/provenance/MANIFEST.md`
  — historical source/binary inventory, with explicit limitations.
- `AGENTS.md` and `/home/azureuser/dataset/BASELINE.md`
  — binding architecture, contracts C1–C5, milestones M1–M5,
  admission and freeze rules.

**Bottom line:** Metal can already execute fast native scalar code.
The remaining work is making **more JavaScript enter, leave and reuse**
that code **safely**, and ensuring that SPP/parallel/native compilation
actually improves whole-program performance.
