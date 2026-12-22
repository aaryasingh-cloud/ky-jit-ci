# JX execution ABI experiment, 12 December 2026

## Implemented scope

Linux x86-64 Tier-1 consumes the VM register file in place. Only the emitter and a standalone test changed. The driver remains opt-in. This checkout had untracked baseline compiler sources when the experiment started. The patch requires the corresponding baseline tree and cannot be applied to a pristine HEAD on its own.

| Value | Guard and machine operation | Observable result |
| --- | --- | --- |
| Int | Check the live tag. Compare sign-extended i32 operands with signed conditions. | Unary plus retains Int. Negative integers sort before positive ones. |
| Float and Number | Copy the f64 payload bits into a Float slot for unary plus. | Retain NaN payloads and minus zero. COMISD comparisons still use unordered handling. |
| Bool | MOVZX from the one-byte payload for comparison, truthiness and unary plus. | Padding is irrelevant. False converts to positive zero. |
| Undefined and Null | Compare the tags when either operand is nullish and equality is strict. | Distinct under strict equality. Unary plus yields NaN and positive zero respectively. |
| Other | Use the existing helper at the original PC. | BigInt boxes, Symbol, wrapper objects, strings and custom coercion stay with the runtime. |

CheckBase skips the synthetic handler for a non-nullish receiver. A nullish base takes the original throwing operation before key conversion. No property value or prototype is inferred by this check.

An in-place Number(-0) conversion reads the sign bit from the source before touching the destination. The float store saves that word across the existing release guard, writes the Float tag and restores the payload. The regression test compares IEEE bits for separate and overlapping registers. On an object miss the original source and destination are intact when the runtime begins ToPrimitive.

## Shared contract and limits

The current 32-byte Rust Value is owned by the live VM frame. Layout probes are specific to the process and toolchain. A layout probe is insufficient to establish a portable ABI. In particular a full word read of Bool or Int padding in the existing layout probe needs independent review. Active scalar paths add no stack slots, heap references, safepoints or changes to the calling convention. Existing synthetic fallback pins frame objects, builds a holder, and executes a resume module. That transfer remains expensive. The native root bridge distinguishes semantic CanonicalRoot from physical GcHandle. Compaction requires rebinding physical handles. No raw address should survive reentry.

### Proposed next interfaces, unimplemented

1. Publish a shared own-data recipe with heap identity, receiver kind, shape generation, key identity, descriptor attributes, slot bounds and action. Admit stable own data only. Inherited hits require a separate prototype validity witness. A store must check writability and use the canonical barrier before reporting success. A miss resumes before effects. A completed write resumes after effects. Proxies, exotic objects, accessors and sidecars use the generic operation.
2. Keep the VM caller rooted and identify arguments by frame ID and register indices. Resolve a contiguous borrowed range only within a no-reentry interval. Reacquire after any stack growth. Materialize observable arguments, rest, suspension or mapped aliases through the existing call path. Preserve callee realm, receiver mode, environment, return PC, result slot and exception edge.
3. Prefer unboxed numeric temporaries with exact state maps first. NaN boxing needs a collision strategy and traced payload handles. Explicit compact tags need an escape for full-width doubles and Symbol IDs. Both require ownership, suspended-frame and moving-GC tests. Measure all conversions and root maintenance before changing register storage.
4. Reuse verified PC-SSA effects and the Metal continuation protocol. Require exact live roots and pre/post-effect PC phases on deoptimization. No proof or native transfer policy changed here.

## Indexed access and evidence

The integer ToPropKey leaf copies only an Int and resets tpk_stage and tpk_obj on the live frame. The load probe borrows the key and receiver, resolves the current object, requires an Array shape without named fields, and declines proxies, indexed descriptors, length overrides, named sidecars and indexed accessors. Negative indices, holes, out-of-bounds accesses and owned buffers decline. A borrowed reference never crosses a register write. The result may be an ObjectRef because there is no collection or reentry between the load and the rooted destination write. These two SysV leaf calls remain helper work. The aggregate helper counter excludes them.

For a missing index, the TdzSentinel hole fails the value guard. The probe returns zero without writing, the existing property path resumes at GetProp, and an inherited index can answer. A deleted index with prototype value 9 returned 9. An own getter and a Proxy each produced exactly one effect and the expected result.

The original uncorrected executable failed the existing new-object identity test (12 instead of 112) and the signed comparison probe (12 instead of 3). Exclude it from Richards timing. A concurrent update to baseline/mod.rs occurred after the conversion-only build. Both arms below use the same updated module and include scalar fixes. The comparison isolates the nullish checks, receiver checks and indexed path together.

| Five-trial median on Richards COUNT 50 | Corrected control | Final candidate |
| --- | ---: | ---: |
| Compile plus run, ms | 2103.73 | 196.31 |
| Retired instructions, whole process | 11493902085 | 1521927253 |
| Cycles, whole process | 6898924515 | 718759919 |
| Peak RSS, KiB | 51544 | 24412 |
| Code bytes | 135779 | 140575 |
| Compile time, ms | 1.961 | 2.121 |
| VM operation transfers | 3046 | 23 |
| Native calls | 3443 | 3443 |
| Checksum | 10547055 | 10547055 |

The 10.72x result is for this reduced development workload. VM-only took 61.70 ms. The original Richards I/O and time adapters were replaced by no-ops and COUNT adjusted. Separate traced executions mapped every transfer to its verified bytecode PC. The remaining 23 were 12 GetPropConst, 10 SetElem and one NewArray. No dynamic opcode denominator was measured. Neither the transfer reduction nor the number of functions compiled is a native coverage percentage. The 1,000-read indexed loop went from 3,003 transfers to 3 and 831.89 ms to 24.41 ms. VM-only took 16.46 ms.

## Verification and reproduction

Evidence directory on the VPS is /mnt/kyvelix-builds/astra-abi-3980895. The tested checkout is main at 4daf82b19dc644fcb12b817c405baad802e7ca76 plus dirty and untracked files. See status, pre.sha, width.sha, index.sha, binaries.sha and binaries.md5. The emitter-only diff against the incoming untracked source is abi.patch. The shared index was untouched.

Build used rustc 1.100.0, cargo build --locked --offline --no-default-features --lib -j3 with isolated CARGO_TARGET_DIR, CARGO_PROFILE_DEV_DEBUG=0, CARGO_PROFILE_DEV_OPT_LEVEL=0 and CARGO_INCREMENTAL=0. Tests were linked with rustc --edition=2021 --test against that rlib. Run the standalone test executable with --test-threads=1. The ignored measurement harness ran separately with ASTRA_INPUT. final.py alternated execution order on CPU 9 using perf stat. Node v22.23.5 ran the same JS via -e. Process metrics include the Rust test harness or Node startup. Internal JX timings exclude parsing and bytecode lowering. Other VPS builds were active.

Passed 35 baseline_native tests, 17 non-LLVM metal_gc_integration tests, 12 vm_ic tests and the new scalar_conversion_abi test. The final matrix has 205 successful executions of 17 fixtures across five modes with equal numeric outputs. The larger runs also matched (COUNT 500 checksum 104934330 and COUNT 5000 checksum 1048807080). The first scale sweep had CPU overlap, so use the independent repeat for timing. The candidate still made 23 VM transfers at both larger sizes. Tests saw no Tier-1 collections on Richards. No claim of moving-GC stress in this workload.

Open gates include release builds, default-feature Metal execution, forced collection through the new paths, strict Test262, Acorn, Mustache, packaged startup, full dynamic coverage, general guest-call windows, compact state and a shared store ABI. No release admission or change of default tier.

The independent COUNT 5000 repeat had three runs per mode. Median internal time was 3.303 s in Tier-1 and 4.209 s in VM-only. Whole-process medians were 3.33 s Tier-1, 4.23 s VM-only and approximately 0.06 s in each Node mode (coarse wall timer). Tier-1 retired 13.851 billion instructions versus 0.404 billion in V8 JITless and 0.242 billion in default V8. The remaining 2,468,878 counted generic helpers warrant profiling. See repeat.jsonl and checked.
