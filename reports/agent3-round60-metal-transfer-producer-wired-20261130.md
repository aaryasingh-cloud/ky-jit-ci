# Round 60 — a compiled-Metal producer now drives the native→VM transfer path

Date 2026-11-30 UTC. Closes the Round-59 §6 open item: *"the emitted transfer
record does not yet carry the `NativeVmExit` identity fields"* was fixed last
round; what remained was that **nothing in the tree ever emitted a transfer
record from a real compiled Metal function**. `LlvmGc::emit_transfer_stub` and
`TransferRecord::from_exit` had no production caller, and the receiver
(`jx_deopt_transfer`) was a symbol no emitted code referenced.

This round wires the two halves together on the **in-memory JIT path**.

---

## 0. Ownership boundary — expansion granted by the user

The user chose *"Target the in-memory JIT path."* In exchange, two files
outside the original five were made writable:

| File | Status |
|------|--------|
| `src/backend/metal_dispatch.rs` | **writable this round** (boundary expansion) |
| `src/backend/llvm/builder.rs` | **writable this round** (boundary expansion) |

Edits there were kept minimal and are all transfer-related. No other file was
touched. Forbidden paths (`src/ir/**`, `src/opt/**`, `src/verify/**`,
`src/vm/**`, `src/runtime/**`, `src/gc/**`, `src/lower/**`, `src/bin/jx.rs`,
`src/bin/jx/**`, `src/artifact/**`, `src/tiers/**`, `src/ic/**`,
`src/backend/mssa/{producer,transfer_proof}.rs`, `src/backend/cranelift/**`,
`Cargo.toml`, `src/spp_bridge.rs`) were **not** modified.

---

## 1. What landed

### 1.1 Producer side — `src/backend/llvm/gc.rs` (owned)

| Item | Detail |
|------|--------|
| `emit_transfer_stub(module, builder, record, frame_ptr)` | Now takes the **live frame pointer**. Emits the record global, the location array, the frame-size constant, and a **2-argument call** to `TRANSFER_STUB_SYMBOL` (`i32 (ptr record, ptr frame)`), then `ret`s a value of the function's return type. No `unreachable`: the in-memory JIT path calls the entry point from Rust, so `ud2` would be a SIGILL, not a transfer. |
| `TransferStubOutcome::Emitted { global, verdict }` | The verdict is the callee's return value, carried in LLVM. `decline_reason()` exposes why a stub was not emitted. |
| Callee signature | `i32 (ptr, ptr)` — the receiver needs the live frame pointer to read spilled values, and returns a verdict. |
| `TransferRecord::from_exit(map, identity)` | Now uses `continuation::wire_exit_tag`, so an exit whose tag does not fit the wire field **declines** instead of being truncated into a different exit. |
| `emit_location_array` / `LOC_KIND_*` (`pub`) | Per-exit location arrays, named per exit tag. |
| Identity gate | `record.identity.is_none()` ⇒ `TransferDecline` — an artifact whose only exit is a guaranteed rejection is not emitted. |

### 1.2 Continuation vocabulary — `src/backend/mssa/continuation.rs` (owned)

| Item | Detail |
|------|--------|
| `wire_exit_tag(&ExitKind) -> Option<u32>` | The one vocabulary the lowering site and the receiver share. `None` ⇒ no tag ⇒ no transfer. |
| `ExitStateTable::vm_transfer_exits()` | Iterator over `(MInstId, &ExitStateMap)` for exits that transfer. |
| `exit_live_values_are_integer(mfunc, map)` | Payload gate: `JxTransferValue` carries no payload tag, so only integer machine values are transferable. |

### 1.3 Lowering — `src/backend/llvm/builder.rs` (writable, boundary expansion)

| Item | Detail |
|------|--------|
| `transfer_records: HashMap<MInstId, TransferRecord>` + `set_transfer_records` | The builder consults the table at every exit site. |
| `lower_vm_transfer(inst_id)` | Emits the spill alloca **and the transfer call** for an admitted exit. |
| `build_transfer_return`, `zero_value`, `as_i64_word` | Return-value construction for the now-returning exit block. |
| `lower_trap` / `lower_deopt` / `lower_guard(inst_id)` | Consult the table; an exit with no admissible record **keeps its generic runtime trap**. |
| Alloca placement | Inserted with `position_before(&entry_terminator)`, **not** appended. Appending after a branch produces unreachable code and fails `func.verify(true)` with *"Basic Block in function 'jx_func_0' does not have terminator!"*. |

### 1.4 Receiver + shim — `src/backend/metal_dispatch.rs` (writable, boundary expansion)

| Item | Detail |
|------|--------|
| `TRANSFER_RESUMED` / `TRANSFER_DECLINED` | Verdict words the emitter's callee returns. |
| `TransferVerdict` + `last_transfer_verdict()` | The shim's real verdict travels in a thread-local, because the exit block must `ret`. |
| `NATIVE_EXIT_RECEIVER` / `NativeExitReceiver` / `NativeExitReceiverGuard` / `with_native_exit_receiver` | Publishes the module and VM the record must attest to. |
| `establish_exit_identity(func_id)` | Reads the identity off the published receiver — never invented. |
| `extern "C" fn jx_deopt_transfer(record, frame) -> i32` | The shim the emitted code calls. |
| `receive_transfer` | Validates identity, reads each `LOC_KIND_STACK` word with `read_volatile` at `frame_ptr + offset`, rejects `offset >= 0 \|\| offset % 8 != 0 \|\| -offset > frame_size`, rejects a register index `>= entry.register_count`, then hands the assembled `NativeVmExit` to `build_native_vm_exit` → `install_native_vm_exit` → `resume_installed_native_vm_exit`. |
| `build_transfer_records(mfunc, func_id)` | Producer-side record construction. |
| `MetalDispatcher::execute_native_with_vm_transfer(module, vm, view, func_id, args, resume_pc)` | **The production entry point.** |
| `helper_symbols()` fix | Now inserts `TRANSFER_STUB_SYMBOL` into the registry. It was previously only reachable via `helper_shim_address`, which `helper_symbols` never called — so the symbol was unresolvable for any emitted artifact. |
| `compile_via_llvm` | Builds the transfer records and calls `builder.set_transfer_records(...)` before `build_function`. |

### 1.5 C4 state reconciliation conventions (pinned, matching `producer.rs` exactly)

- **Frame pointer:** one `alloca [N x i64]` in the entry block; the pointer handed over is one-past-the-end; each record location is rewritten to `Stack(-8*(N-i))` — negative, 8-aligned, within `frame_size = 8*N`. This satisfies `producer.rs::location_is_expressible` exactly.
- **Register reconciliation:** `value_to_register[v] = v.0` (PC-SSA `ValueId` ↔ VM register 1:1), same as `transfer_proof.rs:216`.

---

## 2. Tests — `tests/metal_continuation.rs` (owned)

**31 passed, 0 failed** (round-59 baseline: 23).

Updated the 3 pre-existing call sites to the 4-arg `emit_transfer_stub` +
verdict-carrying `TransferStubOutcome`, and rewrote
`the_transfer_stub_is_an_elf_import` to assert the call **and** the `ret`.

New this round:

| Test | What it proves |
|------|----------------|
| `a_guard_with_an_admissible_record_emits_a_real_transfer_call` | A guard with an admissible record emits the real 2-arg call, not a generic trap. |
| `an_exit_without_a_record_keeps_its_generic_runtime_trap` | Fail-closed: no record ⇒ generic trap. |
| `the_transfer_receiver_is_a_real_resolvable_process_symbol` | `resolve_runtime_symbol(TRANSFER_STUB_SYMBOL)` resolves. |
| `the_transfer_receiver_declines_a_null_record_or_frame` | Null record / null frame ⇒ decline, no VM touch. |
| `the_receiver_reads_a_live_frame_and_resumes_the_vm` | **End to end.** A real native frame, a record whose `Stack(-8)` location points into it, a published receiver, and a VM that resumes at the record's PC and runs the continuation exactly once. |
| `the_receiver_declines_a_value_outside_the_declared_frame` | `frame_size = 8` but offset `-16` ⇒ refused before the VM is touched. Proves the frame-size claim is enforced. |
| `the_receiver_declines_a_register_outside_the_frame` | Register 3 in a one-register function ⇒ refused. The register file is the VM's; a producer cannot widen it. |
| `the_receiver_declines_a_record_from_another_module` | Identity mismatch ⇒ refused before a single word of state is read. |

---

## 3. Measured results (this binary)

| Suite | Result |
|-------|--------|
| `cargo build --bin jx` | clean (`Finished dev profile`), pre-existing warnings only |
| `cargo build --lib` / `cargo check --lib` | **0 errors** |
| `cargo check --test metal_continuation` | clean |
| `tests/metal_continuation` | **31 passed, 0 failed** (was 23) |
| `backend::llvm::gc` | **20 passed, 0 failed** (was 19) |
| `backend::mssa` | **64 passed, 0 failed** |
| `vm::native_transfer` | **31 passed, 0 failed** |
| `tests/metal_gates` | **7 passed, 0 failed** |
| `tests/metal_adversarial` | **13 passed, 0 failed** |
| 5 kernel checksums | fib=832040, mandelbrot=97350000, spectral=0, fannkuch=-29539, nbody=-5902 — **all exact** |

---

## 4. Known reds — none attributable to this change

### 4.1 `tests/metal_artifact::shapes_needing_runtime_calls_produce_no_artifact` — **other agent's file**

17 passed, 1 failed. The failure is on `let o={x:1}; o.x;`, refused with
`Metal scalar bridge: return representation not proven`.

- The message comes from `src/bin/jx/llvm_entry.rs:2768`, inside `view_one`'s
  **Pass 1** (lines 1601–2780). Symbol extraction happens at line 3495, in
  `prepare`'s artifact emission — strictly *after*. So my `helper_symbols()`
  addition (which can only make symbol resolution *more* permissive) cannot be
  involved.
- `src/bin/jx/llvm_entry.rs` was modified by another agent at **03:21 UTC
  today** and was mid-edit (8 → 4 → 0 compile errors) during this round;
  `tests/metal_artifact.rs` was last touched 2026-11-29T20:08.
- The artifact **is** correctly refused: exit 1, empty stdout, no files
  written. Only the message vocabulary is narrower than the test's enumerated
  list. The refusal names a real, specific gate.
- `tests/metal_artifact.rs` is mine but `llvm_entry.rs` is forbidden, so this
  is reported rather than "fixed" by widening the assertion.

### 4.2 `cargo test --lib backend` — 296 passed, **17 failed**

| Group | Count | Cause |
|-------|-------|-------|
| `backend::x86_64::simd::*` + `temp_vec_probe` + `kernel_spill_counts_are_pinned` | 16 | `src/backend/x86_64.rs:17248` parser: `"1:90: Illegal return statement"`. Another agent edited `src/backend/x86_64.rs` at **03:04 UTC today**. |
| `backend::llvm::builder::tests::{test_builder_helper_call_emits_the_spec_abi, test_builder_scopes_safepoint_maps_to_the_entry_function}` | 2 | `helper_arg_kinds` (`src/backend/metal_dispatch.rs:709`) is a deliberate allow-list ending `_ => return None`; `RuntimeHelper::CallFunction` is **not** in it, so `lower_helper_call` declines with *"no native wire encoding is specified for its arguments; falling back to JX-VM bytecode"*. |

The two builder reds are **not** caused by this round: `helper_arg_kinds` was
not modified, and the narrowing is documented in the function's own doc
comment (the tag derivation is sound only for the single-tagged-slot family).
Adding a `CallFunction` row would be a wire-ABI change with soundness
implications and is out of scope; the tests predate the narrowing.

---

## 5. `regress_gate.py` — REGRESSION, not attributable to this change

`VERDICT: REGRESSION` — **118 newly-failing, 3 newly-passing, kernel
mismatches: 0**.

Full categorization of all 118 (the script prints only the first 50):

| Category | Count |
|----------|-------|
| `language/expressions` | 76 |
| `language/statements` (class, for-of, using, with, function) | 42 |

Every failing path is **pure VM-path language semantics**. None exercises the
Metal native path. Representative error, unchanged from the round-59 report:

```
jx: native: legacy native lowering declined before entry: fallback: `try`/`throw`
    (the bytecode path lowers them to the VM handler table) | vm: TypeError: Undefined is not a function
```

Round 59 was 122 newly-failing; it is now 118 — the trend is *improving* as
other agents land VM-path work. My change touches only
`src/backend/llvm/{gc,builder}.rs`, `src/backend/metal_dispatch.rs` and
`src/backend/mssa/continuation.rs`, none of which is reachable from the
interpreter.

---

## 6. Limitations — stated plainly, fail-closed by design

### 6.1 No in-tree production call chain joins the two halves

`compile_via_llvm` is reached only from `execute_native` ← `get_or_compile`,
whose in-tree callers (`src/tiers/dispatch.rs:106,118`, `src/bin/jx.rs:973`,
`src/bin/jx/llvm_entry.rs`) are all forbidden files.
`dispatch_verified_bytecode_v2` delegates to `MetalV2ScalarRegion` in
read-only `src/backend/llvm/native_v2.rs`, which emits LLVM IR text directly
and never goes through `MssaBuilder` / `LlvmBuilder` / `LlvmGc`.

**Mitigation landed:** the new public
`MetalDispatcher::execute_native_with_vm_transfer(...)` entry. No in-tree
caller invokes it yet.

### 6.2 No in-tree caller can supply a truthful resume PC

There is no bytecode→PC-SSA lowerer in tree, so no caller can supply the
correspondence between a bytecode PC and a PC-SSA exit. `build_exit_state_table`
derives each exit's PC as `base_pc + inst_id.0`, which is only truthful given a
real base PC.

**Decision: fail-closed.** Thread-local `NATIVE_EXIT_RESUME_PC` starts `None`;
`build_transfer_records` returns an **empty map** when it (or the identity) is
missing, so every exit keeps its generic runtime trap. A caller that *does*
know the correspondence enables it via `set_native_exit_resume_pc(pc)` +
`execute_native_with_vm_transfer(...)`.

This is reported rather than papered over: **in production today, no exit
transfers.** The machinery is wired, tested end to end, and gated.

### 6.3 No production `PcssaFunctionView` contains a Guard/Trap

So `compile_via_llvm` never sees a VM-transferring exit in production.
`register_pcssa_view` production callers are all forbidden files.

### 6.4 Receiver scope

Only the **module entry function** can be resumed: the assembled `Frame`
matches `run_with_env` (`env: None`, `this_val: Undefined`, `ctor_this: None`,
handlers from the entry function). Any other function id declines.

---

## 7. Concurrency notes

Two other agents were editing throughout:
- `src/ir/pcssa/spp_adapter.rs` + `src/verify/spp.rs` + tests (SPP)
- `src/opt/**` + `src/ir/summary/**` + `src/verify/**` + `tests/verify/**` +
  `tests/metal_gates.rs` (T3)
- plus `src/bin/jx/llvm_entry.rs`, `src/backend/x86_64.rs`,
  `src/gc/generational.rs` (seen via mtime at 03:21, 03:04, 03:23 UTC)

`src/bin/jx/llvm_entry.rs` broke the bin build mid-round (8 compile errors,
all `cannot find value` / `pattern does not mention field ty` in that file).
Per the build-break protocol I waited and retried rather than editing it; it
converged to a clean build at 03:35 UTC and all suites were re-run against it.

---

## 8. Scratch

`/tmp/opencode/metal-aot-transfer/` holds only `md.bak` (184 KB, a pre-edit
backup of `metal_dispatch.rs` used to revert a temporary debug `eprintln`).
No stray `eprintln!`/`println!`/`dbg!` remains in any of the four source files
touched. No log exceeds 20 MB.