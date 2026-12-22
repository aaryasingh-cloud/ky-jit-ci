# Round 59 — the native→VM transfer record carries the identity the receiver validates

Date 2026-11-29 UTC. Closes the Round-58 §6 limitation: *"the emitted transfer
record does not yet carry the `NativeVmExit` identity fields, so
`validate_native_vm_exit` passes on in-process tests but not on real AOT
artifacts."*

Files touched (all owned): `src/backend/llvm/gc.rs`, `src/backend/mssa/continuation.rs`,
`tests/metal_continuation.rs`. No file under `src/vm/**`, `src/artifact/**`,
`src/bin/jx/**`, `src/backend/mssa/{producer,transfer_proof}.rs` or
`src/backend/llvm/{builder,pipeline,emit,debug,native_v2}.rs` was modified.

## 1. What landed

| Item | File | Detail |
|------|------|--------|
| `NativeExitIdentity` | `src/backend/mssa/continuation.rs` | 5 fields — `bytecode_version: u32`, `bytecode_hash: [u8;32]`, `heap_owner: u64`, `relocation_epoch: u64`, `function_id: u32`. `Debug/Clone/Copy/PartialEq/Eq`, **no `Default`** |
| `NativeExitIdentity::establish(&BytecodeModule, &Heap, u32)` | same | hash = the receiver's own `verified_bytecode_hash(module)`; heap fields read off the heap, never passed in |
| `TransferRecord.identity: Option<NativeExitIdentity>` | `src/backend/llvm/gc.rs` | attached at the record level, not in `ExitStateMap` |
| `TransferRecord::from_exit(map, identity)` | same | signature widened; admissibility logic unchanged |
| `TransferDecline::MissingIdentity` | same | `emit_transfer_stub` declines **before** the signature gate when identity is absent |
| `JxTransferRecord` widened 56 B → **112 B** | same | identity block first, then the existing state fields |
| `transfer_record_type` | same | LLVM struct now 15 fields, `[32 x i8]` hash first |
| `build_record_value` | same | hash written as a real `[32 x i8]` const array via `ArrayValue::new_const_array` |
| Tests | `gc.rs` (+2), `tests/metal_continuation.rs` (+1) | see §4 |

### 1.1 Wire layout (`repr(C)`, 15 `offset_of!` assertions in `gc.rs`)

| Offset | Size | Field |
|--------|------|-------|
| 0 | 32 | `bytecode_hash` |
| 32 | 8 | `bytecode_pc` |
| 40 | 8 | `heap_owner` |
| 48 | 8 | `relocation_epoch` |
| 56 | 4 | `phase` |
| 60 | 4 | `value_count` |
| 64 | 4 | `gc_ref_count` |
| 68 | 4 | `frame_size` |
| 72 | 4 | `state_id` |
| 76 | 4 | `exit_tag` |
| 80 | 4 | `bytecode_version` |
| 84 | 4 | `function_id` |
| 88 | 8 | `reserved` (stays zero) |
| 96 | 8 | `values` ptr |
| 104 | 8 | `gc_refs` ptr |

Size 112, align 8. The layout is pinned three ways: Rust `size_of`/`align_of`/
`offset_of!` assertions, a second test that builds the LLVM struct type and
checks it through `TargetData` (`get_store_size`/`get_abi_alignment`/
`offset_of_element` against the data-layout string), and the artifact test that
reads the emitted global back field-by-field.

### 1.2 Why identity is *not* in `ExitStateMap`

`ExitStateMap` is constructed with full struct-literal syntax in four read-only
files — `src/backend/mssa/producer.rs:648`, `src/backend/mssa/transfer_proof.rs:244`,
`src/backend/llvm/native_v2.rs:1135`, `src/vm/native_transfer.rs:834`. A new
required field would break their compilation. Identity is a property of the
*transfer*, not of the exit map, so it belongs at the `TransferRecord` layer
where the caller that knows the module and heap can supply it.

## 2. Decline, don't guess

`emit_transfer_stub` returns `TransferDecline::MissingIdentity` when
`record.identity.is_none()`, before the signature gate. A declined transfer
emits no global, no call, no import — the existing
`a_declined_transfer_imports_nothing` contract still holds, and
`transfer_record_declines_without_identity` pins that the block is left
untouched. This is the C4 answer to F3: a record that cannot name its module and
heap is one the receiver will refuse, so the producer refuses first.

## 3. The artifact test

`--emit-artifact` stops at a standalone image and never emits a transfer stub,
so the artifact's job in the test is to prove the native half of the program
really exists and is self-consistent. The test:

1. drives `jx --emit-artifact <out> <src>` on a source the scalar bridge
   admits (`const a = [1.5, 2.5, 3.5, 4.5]; let s = 0.0; for (const x of a) s += x; s;`),
2. decodes the `.jxma` manifest and checks its hashes against the `.o` and the
   image on disk,
3. establishes identity from the bytecode the *same source* lowers to
   (`BytecodeLowerer::lower_eval_source`) and a live `reference::Heap`,
4. emits the stub and reads the `jx_transfer_record` global's initializer back
   through `get_field_at_index`, asserting the hash bytes, `bytecode_version`,
   `heap_owner`, `relocation_epoch`, `function_id`, the resume PC, the reserved
   word, and both counts — by index, so a reordered record fails in the test
   rather than in a receiver reading the wrong offset.

## 4. Measured results (this binary, `sha256 1ebe0d53…`)

| Suite | Result |
|-------|--------|
| `cargo build --bin jx` | clean (`Finished dev profile`), pre-existing warnings only |
| `tests/metal_continuation` | **23 passed, 0 failed** (was 22) |
| `backend::llvm::gc` | **19 passed, 0 failed** (was 17) |
| `backend::mssa` | **64 passed, 0 failed** |
| `tests/metal_gates` | **5 passed, 0 failed** |
| `tests/metal_adversarial` | **13 passed, 0 failed** |
| `vm::native_transfer` | **31 passed, 0 failed** |
| 5 kernel checksums | fib=832040, mandelbrot=97350000, spectral=0, fannkuch=-29539, nbody=-5902 — **all exact** |

## 5. `regress_gate.py` — REGRESSION, not attributable to this change

`VERDICT: REGRESSION` — 122 newly-failing, 1 newly-passing, **kernel mismatches: 0**.
Every failing path is under `language/expressions/*` (compound-assignment 17,
class 12, dynamic-import 8, bitwise/addition/division/call/assignment …) — pure
VM-path semantics. Attribution:

- `S11.13.2_A5.5_T3.js` (compound assignment `x -= y`, `PutValue` on an object
  environment record) fails with `vm: TypeError: Undefined is not a function`
  after the legacy native path declines before entry. That is exactly what
  committed change `7a071b5` ("fix(vm): short-circuit RHS deferral, strict
  PutValue, sloppy this boxing, runtime globals" — `src/lower/semantic_to_bytecode.rs`
  +694, `src/vm/ops_calls.rs`, `src/bin/jx.rs`) altered; its own message records
  the trade ("with 156/181 (was 144/181)").
- `tests/constraint_hygiene::test_no_ungated_println_eprintln_in_src` fails on
  `src/vm/ops_async.rs:4534` — another agent's in-progress VM work.
- `tests/final_net`: `hunt_print` (`hunt_211`: `print({a:null})` → `0`) and
  `clean_rejections_never_signal_a/b` (`csBR_142/143`) — same VM print/`ops_async`
  area.

None of it can reach this change: `emit_transfer_stub`, `TransferRecord::from_exit`
and `NativeExitIdentity` have **zero production callers** outside `gc.rs` (grep:
only `gc.rs` definitions, its own tests, and `tests/metal_continuation.rs`), and
the failing cases' own output shows the VM tier producing the error.

## 6. Hygiene

- No `println!`/`eprintln!` in either owned `src/` file.
- The only non-`#[cfg(test)]` `expect` is `gc.rs:607`, a documented internal
  invariant (`emit_transfer_stub` establishes identity before `build_record_value`
  runs, so it is always `Some`).
- Scratch `/tmp/opencode/metal-wire/` is removed by the test itself; 4 KB, empty.
- No verification check weakened; no checksum, ABI constant or assertion relaxed.

## 7. Still open

1. **No production caller wires identity yet.** `transfer_proof.rs` emits its own
   five-argument IR (`@jx_deopt_transfer(ptr, ptr, ptr @hash, ptr, i32)`) rather
   than going through `emit_transfer_stub`, and `producer.rs` builds the
   `NativeVmExit` directly. The widened record is now correct and tested; the
   next step is a producer that calls `from_exit(map, Some(identity))` and
   `emit_transfer_stub` so a real AOT artifact ships the record.
2. **A widened record is necessary, not sufficient, for admissibility.**
   `validate_native_vm_exit` also requires `exit_map.bytecode_pc == top.pc`,
   `transfers_to_vm()`, empty `unresolved`, `frame_size != 0`, empty
   `active_leases`/`unresolved_guards`, and a matching realm global. The new test
   asserts identity carriage, not full admissibility — by design.
3. The VM-path `regress_gate` regression in §5 belongs to the VM owner.