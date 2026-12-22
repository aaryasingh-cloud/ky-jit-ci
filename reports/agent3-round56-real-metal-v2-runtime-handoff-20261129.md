# Agent 3 / Metal — Round 56: executable LLVM V2 machine-to-VM handoff

## Executive result

**Genuine native LLVM machine-code exit is verified in the existing register JX-VM**. This is no longer a constructed receiver fixture. The new `src/backend/llvm/native_v2.rs` uses verified register bytecode to create executable LLVM JIT instructions, writes actual machine values into live stack spills and supplies their real frame-pointer-relative locations and full module/PC/effect-phase identity to `jx_v2_runtime_transfer`. The transfer invokes the **existing** `Interpreter::install_native_vm_exit_v2` or independently owned `..._rooted` and resumes via `resume_installed_native_vm_exit` without re-entering JS source/AST.

The new code is opt-in `MetalV2ScalarRegion::compile` / `run_and_resume` / `run_and_resume_with_forced_native_gc`. **It is not yet the general production tier's JX-MSSA LLVM lowering.** Existing optimized fast paths were preserved.

## Machine-code scope and acceptance

| Scenario | Independently compiled evidence | Scope/limitation |
|---|---|---|
| A. Basic continuation | **PASS** | LLVM-executed i32 Add/Const, sign-zero and NaN payload, exact non-entry PC |
| B. Guest call/effect boundary | **PASS (restricted)** | LLVM CALL enters the existing JX-VM once for a proven zero-argument primitive-return function; real `AfterCall(origin)` transfer; **external side-effecting callback not yet certified** |
| C. Physical ordinary identity | **PASS (restricted)** | LLVM calls existing VM allocation/property helpers with an opaque canonical token, same physical GcHeap, VM identity/properties agree |
| D. Moving GC | **PASS (restricted)** | Native nursery copy really moves the physically pinned object at an LLVM-called poll, checked handle survives transfer; **not a generic pointer/derived-pointer stackmap** |
| E. Throw/finally | **PASS (restricted)** | Native scalar/object throw enters real VM exception/finally machinery, uncaught replay rejected |
| F. Suspended execution | **NOT CERTIFIED** | No generator/async native state producer or later resumed compiled activation |

Validation refuses unproven i32 widening, unsafe prototype key, unexpected guest state, foreign/invalid handle, uncovered canonical roots, stale code hash/PC, and unverified lifecycle.

## Fresh pinned verification

| Campaign | Result |
|---|---|
| Real LLVM JIT V2 tests | **16/16 PASS** |
| Targeted existing + new VM / native-root Rust tests | **130/130 PASS** |
| Agent 2 actual cross-realm Rust tests | **12/12 PASS** |
| Canonical semantics property tests | **3/3 PASS** |
| LLVM continuation/stackmap metadata tests | **21/21 PASS** |
| **Targeted total, unique tests** | **182/182 PASS** |
| Frozen strict VM-only Test262 | **1314/1314 PASS** |
| Strict relational Test262 | **364/364 PASS** |
| Genuine-realm RegExp Test262 | **274/274 PASS** |
| Original 1295 reclassification | **774 pass / 10 fail / 511 unverified**, zero drift |
| Five existing compiled-kernel outputs vs Node | **5/5 PASS** |

Targeted count comprises 130 Rust unit tests + 12 realm + 3 property integration + 21 LLVM metadata + 16 genuine compiled handoff tests. The Rust unit candidate r4g differs from r4f **only** in the test fixture for Agent2's newly added `RealmRecord.guest_functions`; production code source is byte-identical. No generated binary source was altered during any test (pre/post manifests checked).

## Pinned executable SHA-256
- `compiled_metal_live_test`: `935313cc129c54776b2a9951218691adbaeab4bccda6008db4631c53dd9eff46`
- `vm_only_cli`: `cae7cbfaaa01b06e6fedc35c3da66ceb04a2a83d96229ed16ddb8c74fbe575da`
- `llvm_metadata_test`: `945b4082c4b354fc83fe4efc8a5fdc6e1ffd2de44dbd729b64917d4714faac66`
- `rust_unit_test`: `203c493451bcd7dc3c33188968ee82fd35f73539e9190d9993da88ebef8b2e6b`
- `agent2_round55_realms`: `f414843c19bb45e6db6380c7161191dfb009c3b178eed7d790f7efdee0973c8d`
- `agent2_round55_semantic_property`: `ee5d48a315ff0b064232b82118506c6c49d317e9af44b8701b5f370edf009546`

## Production file SHA-256 (r4g)
- `src/backend/llvm/native_v2.rs`: `af5ce54d5145806ef4d7951f748bc7f29df4c6409ba98eea623cfcf5ee70692f`
- `src/backend/llvm/mod.rs`: `63fc11a84c127d536489982d7f27e03044bb10ed4b29689a6fb2dffb6ba375b5`
- `src/vm/native_transfer.rs`: `425c2d861d67fe51f9dac5abe2d34e2146d37d1e4ace742e904da0a4c9877342`
- `src/vm/interpreter.rs`: `bbf6c5338e92cccad4dbafdeaa50bf4bd4f5a474841da9b426a977d601a014a7`
- `src/vm/native_root_bridge.rs`: `76ca4e05b07f874bf75bf099d73258b7e5a4f3d1d5185dde7a4c0a49fc10fe6f`
- `tests/metal_v2_live.rs`: `55601008413d33702dd0301cb5b8894e92ce92eb5181becdd72de6c735447246`

**R4f immutable source manifest SHA-256:** `b680845776664af9df94f1e00ca778148ef58f94e0ea308073bc20c8e90d6f2f`

**R4g immutable source manifest SHA-256:** `48f54565504a7c9ed5760451f35654137bdc367bf1ae00bc67c80d36ad629834`

**Test262 VM-only CLI SHA-256:** `cae7cbfaaa01b06e6fedc35c3da66ceb04a2a83d96229ed16ddb8c74fbe575da`

Runner evidence: `/mnt/sharedata/worktrack/agent3-round56-20261129/real-v2-round56-evidence.json`.

## Unfinished work / fail-closed

- **F** compiled generator/async suspension and later resume needs an actual machine-produced saved frame, latent heap aliases, exact effect boundary, and native reentry; not a synthetic constructed record.
- Non-primary-realm V2 compiled guest execution and nested frame home-realm restoration remain refused.
- The physical native GcHeap cannot independently trace arbitrary out-of-line dynamic `Vec<Value>` references. The verified narrow C/D use opaque strong-root tokens and canonical property algorithms rather than raw native JS reference spills; full safepoint/derived-pointer maps need dedicated backend support.
- This opt-in LLVM JIT producer has not replaced the general legacy C4 transfer path. No source-entry fallback is permitted after native effects.
- Concurrent agents have changed the live tree (including unfinished Cranelift source), so this is a clean **integrated-source isolate** with exact source hashes, **not** a claim that every live-agent change currently builds together.
- Performance times from shared VPS are not valid controlled regression metrics.

**Next implementation milestone:** integrate V2 emission into the existing production Metal lowering path with machine stackmaps and explicit per-realm frame capture, then implement F using a real compiled suspended activation.

