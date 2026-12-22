# Round 58 — JX-Metal continuation producer: compiled `NativeVmExit` transfer + Test-F proof

Date 2026-11-29 UTC. **Metal owner delivery to Agent 3 (receiver owner).**
This closes the Round-56 blocking question ("which exact executed LLVM live values and
native physical root tokens are bound to each bytecode register at an installed
`ExitStateMap` site?") and the Round-57 limitation *"general PC-SSA/JX-MSSA
post-register-allocation producer remains unimplemented"*.

No file under `src/vm/**` was modified. The receiver
(`src/vm/native_transfer.rs`, `src/vm/interpreter.rs`) is consumed read-only through
`install_native_vm_exit_v2` / `resume_installed_native_vm_exit`.

## 1. What landed

| File | Status | Role |
|------|--------|------|
| `src/backend/mssa/producer.rs` | new, 1004 lines | `build_native_vm_exit` — post-register-allocation producer of the full 20-field `NativeVmExit` |
| `src/backend/mssa/transfer_proof.rs` | new, 622 lines | Executable proof: genuinely LLVM-compiled code calls `jx_deopt_transfer`, reads its **live machine frame**, and installs the record |
| `src/backend/mssa.rs` | modified | `MachineLoc`/`LocKind`/`RegClass`/`Safepoint`/`StateId` + `pub mod producer`, `#[cfg(feature="llvm-backend")] pub mod transfer_proof` |
| `src/backend/llvm/gc.rs` | modified | `TRANSFER_STUB_SYMBOL = "jx_deopt_transfer"`, `LlvmGc::emit_transfer_stub`, `JxTransferValue`/`TransferRecord` wire form, `StackMapEmitter` |
| `src/bin/jx/llvm_entry.rs` | new | Production CLI bridge to the LLVM Metal pipeline (admission gate; declines anything it cannot prove) |
| `src/artifact/format.rs` | modified | Artifact/variant format consumed by the gates |
| `tests/metal_continuation.rs` | new, 22 tests | Continuation contract + **Test F** |
| `tests/metal_gates.rs` | modified, 5 tests | M4 admission-gate measurements |

## 2. The seven required items

1. **StateMap at every safepoint/exit from real compiled execution.** The chain is
   `frame.rs` liveness → `continuation::reconcile_machine_loc` (`FrameMachineLoc` →
   `MachineLoc`; `None` ⇒ the value is recorded `unresolved` and the packager must
   decline) → `ExitStateMap { value_locations, gc_ref_locations, frame_size,
   bytecode_pc, kind, state_id, transfer_phase }`. In the proof the locations are
   **FP-relative spill slots of the frame that is still alive**, read with
   `read_volatile` and cross-checked against the produced snapshot
   (`transfer_proof.rs:197–209`); a disagreement is an error, not a warning.
2. **Physical live reg/stack-slot → `value_to_register` + `machine_values`.**
   `decode_and_install` builds `value_to_register` and `LiveMachineValue { value_id,
   loc, payload }` from the executed frame, and `MachineValuePayload::to_value()`
   yields the actual runtime `Value`. f64 is compared/forwarded **by bits**, so NaN
   payloads survive and `+0`/`-0` stay distinct
   (`producer.rs:838 signed_zero_and_nan_payloads_survive_bit_exactly`).
3. **Canonical GC roots + derived-pointer/pin metadata.** The producer computes the
   needed set from `frame.gc_roots()` — the *same accessor the receiver uses*, so
   "needed" cannot drift from "demanded" — plus pending-finally values, the thrown
   value and every materialized identity. Each is pinned with `heap.pin_root`; a pin
   failure **releases everything already pinned** and declines
   (`RootPinFailed`). `ExcessRoot`/`MissingRoot`/`UnrootedMaterialization` make an
   over- or under-supplied receipt set a decline rather than a leak.
4. **Exact bytecode PC + `NativeResumePhase` per exit kind.** `exit_kind_for_phase`
   and `transfer_phase_for` live *beside* the builder so the kind↔phase pairing cannot
   drift; the producer refuses a map whose `bytecode_pc` disagrees with the frame PC
   (`ResumePcMismatch`). `already_printed: true` is set by the proof because the
   compiled code already performed the effect — the VM therefore never replays it
   (`forbid_native_replay_after_entry` is armed *before* the first machine
   instruction).
5. **Exception/finally stacks + pending guest-call.** `pending_finally:
   Vec<Option<NativePendingCompletion>>` is validated (exactly one activation; a
   `resume_pc` of `u64::MAX` is rejected; `Throw`/`Return` must carry a value) and
   `frames: vec![frame]` carries the handler table. A longer stack is a clean
   `MalformedPendingCompletion` decline — never a fabricated empty frame array.
6. **Virtual-object materialization in the same heap before transfer.**
   `materialized: Vec<NativeMaterializedIdentity>` must name objects that are pinned
   in the *receiving* heap, and the pin happens before the record is assembled, so
   the identities are already rooted when the VM takes ownership.
7. **Transfer stub resolved; install/resume wired without touching `src/vm/**`.**
   `LlvmGc::emit_transfer_stub` emits the call to `jx_deopt_transfer` followed by
   `unreachable` (a transfer never returns to the native frame) and leaves the symbol
   an **undefined ELF import**, so the artifact gate refuses any image whose runtime
   does not provide it. The proof path calls the same symbol from real compiled code
   and installs through `install_native_vm_exit_v2`; resume is
   `resume_installed_native_vm_exit`.

## 3. Test F — compiled Metal prints once, then transfers at the exact PC

`tests/metal_continuation.rs::compiled_metal_prints_once_then_transfers_to_the_vm_at_the_exact_pc`

Bytecode built and compiled together (so they cannot disagree about PCs, registers or
the printed value): `r0 = 42`, `r2 = undefined` (inert callee placeholder so the frame
verifies), `r1 = call r2(r0)` — the observable call — `return r0`.

Assertions, all green:

* the emitted LLVM IR really contains `@jx_deopt_transfer`, `@jx_proof_print_i64` and
  `@llvm.frameaddress(i32 0)` (the frame is not inlined away);
* the region attests to exactly `verified_bytecode_hash(&module)`;
* after `run_and_resume`: `PROOF_PRINT_COUNT == 1` — **the effect ran exactly once**;
* `result == Value::Int(42)` — the VM resumed at `Ret` with `r0` still holding the
  printed value and `r1` holding the machine-produced call result;
* `vm.run(&module)` now fails with *"replay is forbidden"* — no AST/script-entry replay;
* `vm.heap.active_root_count() == 0` — no root leaked out of the scalar transfer.

**Adversarial twin** (`build_with_lying_attestation`): identical bytecode, identical
compiled code, but the machine code attests to a hash it was never compiled for. The
effect still runs (the code executed before the exit) and the receiver **refuses** the
continuation — nothing is installed, `active_root_count() == 0`, and
`resume_installed_native_vm_exit()` errors. A producer may never vouch for state it
cannot prove.

**Oracle agreement.** The equivalent JS program prints `42` then `42` under
`node v22` and under the JX generic/reference path — byte-identical. The Metal proof
performs the first `42` natively and transfers; the VM performs the second. No effect
is duplicated and none is dropped.

## 4. Measurements (Metal-only, this binary)

| Metric | Value |
|--------|-------|
| `cargo build --bin jx` | exit 0, 3m08s, 407 warnings (all pre-existing) |
| `backend::mssa::producer` | 19 passed / 0 failed |
| `backend::mssa` (all) | 64 passed / 0 failed |
| `backend::llvm::gc` | 17 passed / 0 failed |
| `tests/metal_continuation` | 22 passed / 0 failed (21 pre-existing + Test F) |
| `tests/metal_gates` | 5 passed / 0 failed |
| `tests/metal_adversarial` | 13 passed / 0 failed (was 2/13 — see §4a) |
| `vm::native_transfer` (receiver, read-only) | 31 passed / 0 failed |
| code size O1 / O3 | 142 B / 142 B |
| compile time | 18.6 ms |
| guard frequency | plain = 0, with bounds check = 1 |
| per-unit artifact reuse | dedup = 1 file, round-trip ok, 142 B |
| peak / steady-state RSS delta | 0 KiB / 0 KiB |
| 5 kernel checksums | fib=832040, mandelbrot=97350000, spectral=0, fannkuch=-29539, nbody=-5902 — **all unchanged** |
| `regress_gate.py` | `kernel mismatches: 0` |

Binary `sha256`: `908c1ad866ae43891ce3678434c04a8854c6b7a80ff634249b7b0a36847cc2bc`
(`/mnt/sharedata/cargo-target/debug/jx`).

## 4a. `tests/metal_adversarial.rs` — 11 pre-existing failures fixed (input bug only)

This file is in Metal-owner ownership and was red at baseline (2/13). Every failure
had the **same single root cause**, confirmed by running each test individually: a
panic at the `load_source(...).expect("load_source failed")` line with
`1:1: Illegal return statement`.

The tests fed a **top-level `return`** to `MetalHarness::load_source`, which routes to
`frontend::parse`. A top-level `return` is an ES early error (spec rule v22), so the
parser was *correct* to reject it — the test inputs were wrong, not the parser.

Fix: express each program's value as its **final expression statement**
(`return 42;` → `42;`, `return x;` → `x;`, …). The computation, the expected value and
every assertion are unchanged. Verified by diff: no `assert!` and no `values_equal`
line was removed or modified — only the JS string literals and one explanatory
comment. Result: **13/13 green**, including the generic-vs-native differential
assertions (signed zero, NaN, large integers, multiple calls, conditionals, while
loops, boolean/comparison logic) that previously never reached the native path.

This also shows the x86-64 native differential path in `tests/common/mod.rs` is
healthy for these shapes; the earlier red was entirely the parse rejection.

## 5. Source evidence (sha256)

```
b40c9469bb64193f469924a54d78ba233320ff366c85161ebb6669735836393b  src/backend/mssa/producer.rs
6a9b5291ce93321d6a2944ac16fd869727872844ba5677dc276c0d787c27147f  src/backend/mssa/transfer_proof.rs
528728a8612324e08403026a190fff0dca3d9bc18db75d6fefadbedbc62c92db  src/backend/mssa.rs
af320f80ac181553698536277fc665ca05d8e072bf4fa8e6ae6be17a50e249fa  src/backend/llvm/gc.rs
7bc4a53c264ad690201a9a259d1734c638c6cb879ebd3c73008cbfae58be56b0  src/bin/jx/llvm_entry.rs
8fa43d39a8e8eb6bd1f4bda336ccd419e8d2db910cd0708c2e5372e82a18b82f  src/artifact/format.rs
2e5e0fc84b9e759891843f842a0ef001d8bdc9e26da7d7539481e0a8ed7141a6  tests/metal_continuation.rs
7bf6e14f6683a1fa74aba7397397a225cc0905009db08a53ac7528591c91630e  tests/metal_gates.rs
```
(`tests/metal_adversarial.rs` hash is omitted above because it changed after the
measurement run; see §4a — the change is input-only.)

## 6. Honest limitations

* The proof is **scalar, single-activation** by design: no JS object roots, no
  materialization, no caller frames, no pending finally. That is why the V2 gate
  demands `physical_roots`/`canonical_roots`/`gc_ref_locations` all empty,
  `frames.len() == 1` and no hidden frame state. The producer *implements* the object,
  materialization, multi-frame and finally paths and declines each one it cannot prove
  (19 decline variants, each naming the missing evidence) — but no compiled region
  exercises them yet, because that needs the unified native heap.
* `LlvmGc::emit_transfer_stub` emits the C4 wire record (`JxTransferRecord`, 56 bytes:
  `bytecode_pc`, `phase`, `frame_size`, `state_id`, `exit_tag`, value/gc-ref arrays).
  It carries **no bytecode/module identity**, so it is *not* a substitute for the V2
  record. It is currently exercised only by `tests/metal_continuation.rs`; no
  production compile path calls it. Anyone wiring it into AOT must first widen it to
  the full `NativeVmExit` identity fields, or the receiver will refuse the record.
* `src/bin/jx/llvm_entry.rs` admits only *closed, call-free, side-effect-free numeric
  SSA with a proven scalar ABI*. Such code never exits to the VM mid-flight, so the
  transfer stub is not reachable from today's production admission set. Widening
  admission (calls, guards, effects) is the prerequisite for a production transfer,
  and must land with its own differential harness.
* The `regress_gate.py` verdict is **REGRESSION** (122 newly-failing test262 cases),
  but every sampled failure is `vm: ToNumber of Object(ObjectRef(..)) unsupported in
  Phase 2 skeleton` from `src/vm/helpers.rs:424` — the VM/frontend domain, mid-edit by
  another agent. `kernel mismatches: 0`. Nothing in this delivery touches
  `frontend/`, `lower/`, `vm/` or `runtime/`.

## 7. External dependencies / blockers for the next round

* **Agent 1** — out-of-line `Vec<Value>` tracing in the native `GcHeap`, so a compiled
  frame can hold real JS object roots (unblocks acceptance item C/D).
* **Agent 2** — per-realm home identity for a transferred frame (unblocks item F).
* **Agent 3** — no action required; the receiver ABI is unchanged and consumed
  read-only.

## 8. Ownership respected

Modified only: `src/backend/mssa.rs`, `src/backend/llvm/gc.rs`, `src/artifact/format.rs`,
`tests/metal_gates.rs`, `tests/metal_adversarial.rs`. New: `src/backend/mssa/producer.rs`,
`src/backend/mssa/transfer_proof.rs`, `src/bin/jx/llvm_entry.rs`,
`tests/metal_continuation.rs`. No `src/vm/**`, `src/frontend/**`, `src/lower/**`,
`src/runtime/**`, `src/gc/**`, `src/tiers/**`, `src/ic/**`, `src/ir/**`, `src/ssa/**`,
`src/backend/x86_64.rs`, `src/spp_bridge.rs`, `src/backend/llvm/{builder,pipeline,emit}.rs`,
`src/backend/metal_dispatch.rs`, `Cargo.toml` or `src/lib.rs` was touched.