# Agent 3 / Metal — Round 57: production V2 dispatcher, native graph roots and real suspended generator re-entry

## What is actually implemented

The regular hybrid CLI's VM-compatibility route now calls
`backend::metal_dispatch::dispatch_verified_bytecode_v2`, which receives the
real verified JX register bytecode module and live JX-VM instance. V2 admission
is **before** native entry; any error after an executed LLVM instruction is
fatal, never replayed via the generic interpreter.

`backend::llvm::native_v2::MetalV2ScalarRegion` JIT emits actual x86-64 LLVM
instruction spills. A real native frame's FP-relative location, tags and
bits are checked by the installed V2 VM handoff. Native GC polls verify the
physical object root identity and stack-spill location, and
`Interpreter::pin_native_gc_graph_for_safepoint` traverses the canonical VM's
complete semantic reference graph before collecting the SAME native GcHeap.
This conservatively pins JS objects reachable through dynamically allocated
`Vec<Value>` fields, prototypes, indexed properties, realms, promise jobs
and parked continuations. No second JS object heap is created.

### Scenario F: supported real sync-generator subset

A genuinely compiled LLVM guest CALL starts a SAME-VM generator and parks its
frame at `GenParamBound`. A distinct compiled
`MetalV2GeneratorSegments` entry executes a certified native body segment
before `Yield`. A later **new LLVM machine-code entry** obtains the saved
register r0 from the SAME parked generator frame, executes certified
`add nsw i32` or a literal, reports exact FP-relative native machine bits,
restores the bytecode PC, and lets the existing VM execute `Yield`/`Ret`.
A forced semantic heap compaction between the two compiled entries is
verified. Stale bytecode/PC, foreign roots, tampered saved registers and
unproven overflow decline before executing the native segment. Runtime
failures must not re-execute effects. This is **not** async suspension or
general compiled generator-body activation and is only callable through the
explicit native segment API.

## Fresh immutable, source-pinned verification

| Test campaign | Verified result |
|---|---|
| Real compiled LLVM V2 cases, including production dispatcher & generator OSR | **28/28 pass** |
| VM canonical-root bridge (incl. dynamic Vec and moving GC) | **9/9 pass** |
| Native V2 transfer receiver and identity | **31/31 pass** |
| VM continuation state | **18/18 pass** |
| VM guest callback protocol | **5/5 pass** |
| Real cross-realm Rust integration | **12/12 pass** |
| Semantic property Rust integration | **3/3 pass** |
| MSSA continuation, native GC, canonical runtime, exceptions | **70/70 pass** |
| LLVM continuation metadata | **21/21 pass** |
| **Targeted compiled/Rust/LLVM total** | **197/197 PASS; 0 failed** |
| Frozen strict VM-only Test262 | **1314/1314 pass** |
| Strict relational Test262 | **364/364 pass** |
| Real guest-realm RegExp Test262 | **274/274 pass** |
| Original 1295 classification | **774 pass / 10 fail / 511 unverified**, exact baseline transitions |
| Five existing compiled numeric kernels vs Node.js | **5/5 identical** |
| Representative CLI hybrid / VM-only / Node.js differentials | **9/9 identical** |

**All 197 selected unique targeted tests completed with 0 failures**, across
28 compiled V2 executions, 133 VM/MSSA/GC/exception Rust tests, 15
realm/property integration tests, and 21 LLVM continuation metadata tests.
The suites ran against the SAME immutable source candidate with 956 source
paths independently verified before and after the relevant campaigns.

These compatibility results explicitly use the pinned `--tier=vm-only`
execution; they do not certify the general hybrid Metal Test262 pass rate.
The five hybrid numeric-kernel passes also do not establish a controlled
performance delta under concurrent VPS load.

## Source & executable identity

R9 immutable source manifest SHA-256: `a69b5284dc1c61a587fb9bb162693fe6349cf3360c324859254e38cbad3d6d2e`

R9 isolated CLI SHA-256: `61b22d5a65160e62f26652fc2cd4c2b5aa69e3eaee276c5e9a30883c81732087`

R9 files (snapshot SHA-256):
- `src/backend/llvm/native_v2.rs`: `9f76131128b877b55a3da6bb0d4756fe18c0c2760d42a61e897e84cfd5fb5228`
- `src/backend/metal_dispatch.rs`: `98ed525093a64581b386c39f0c67b9ff758bd140a1d4fc5318b90ed7398adec8`
- `src/vm/native_transfer.rs`: `9630003c4db9fd2749daa4d3b1f3df52c7ed3699bb40a95d06da18a0deb014a8`
- `src/vm/native_root_bridge.rs`: `9bf21c678f968bddbaa25135181aeae9afa108415623713ad0c57f8f7c2f2074`
- `src/vm/interpreter.rs`: `e728c9978e450cb5a19c75de1a39f4dbcc433181d3599a05bd1338270913a8af`
- `src/bin/jx.rs`: `7f598eccd8c7349a5b208793489a0d0ff371a6c89a1d88ff22f81c50dcd0ea7c`
- `tests/metal_v2_live.rs`: `3aa7071cc50a20892f4b2adb4a3d8f2a4261a0428c51212ad1f181949f71a1d9`


Frozen source snapshot: `/mnt/sharedata/worktrack/agent3-round57-20261129/dispatch-r9-generator-gc`.

The machine-code test output is
`/mnt/sharedata/worktrack/agent3-round57-20261129/dispatch-r9-live.log`;
the exact Test262 ledgers are in `r9-strict1314`, `r9-relational364`,
`r9-original1295`, and `r9-regexp274` under that same worktrack directory.

## Remaining blockers — NOT CLAIMED COMPLETE

1. **General JX-MSSA/Metal lowering:** the regular optimized SSA compiler
   still uses its legacy C4 transfer shape; the V2 codegen is a verified
   narrow bytecode producer selected only on explicit admission. Not every
   native side exit produces an actual V2 continuation.
2. **General native GC stack maps:** live FP-relative opaque receipts and
   canonical handle graph-pinning are proven for admitted slices, but arbitrary
   raw/derived pointers, interior-pointer relocation, native pointer liveness
   from general register allocation and collector-independent tracing of all
   JS dynamic references are **not** certified. They must be rejected.
3. **Full F:** arbitrary real compiled generator/async suspension, pending
   Promise reactions, nested frames, finally/throw continuations and native
   re-entry are not implemented. Certified closed-world synchronous one-yield
   scalar generator segments are the only supported native F subset.
4. Non-primary-realm compiled activation and nested VM/native home-realm
   migration remain refused.
5. Installation/permissioned code lifetime, persisted artifact signing,
   arbitrary materialized objects, per-safepoint derived-pointer fixups and
   broad AOT performance gates remain future integration work.

The shared working tree is modified by other agents; this report certifies
the exact frozen source snapshot and the separately pinned executable, not
all concurrent unreviewed files. No historical Test262 result is attributed
to the VM-only proxy for the general compiled tier.


## Final evidence and binary receipts

Machine-readable verified result ledger:
`/mnt/sharedata/worktrack/agent3-round57-20261129/r9-round57-complete-evidence.json`.

Ledger SHA-256: `80bf40373653404587d55ae1cf777ed02fcaa161c15138237c411ca0fa50db57`.

Five native/VM/Rust integration test executables were copied into pinned receipts: `r9-test-binary-receipts.json` (SHA-256 `10e3fdd51a1f11da85385c5cedc70be3c05c01ec102eefffa9e7e1fd0fe2f926`).

Shared live checkout caveat: while R9 was pinned, another agent added the
`RealmRecord.global_lexical: None` test-fixture field in live
`src/vm/native_root_bridge.rs`. This one non-production-source test-fixture
difference is **not** counted as verified by R9; all other listed implementation
files were byte-identical at final source audit.
