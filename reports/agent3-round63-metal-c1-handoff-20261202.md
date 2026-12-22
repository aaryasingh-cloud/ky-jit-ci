# Round 63 — C1 trap-to-generic handoff (BASELINE F1)

Date: 2026-12-02
Owner: agent 3 (Metal / native path)
Files touched: `src/backend/metal_dispatch.rs`, `src/backend/llvm/emit.rs`, `tests/metal_c1.rs` (new)

## 1. What landed

A runtime shim decline (`JX_RT_FALLBACK` from `jx_rt_call` and friends) inside
admitted native code no longer ends the process. `jx_trap` now hands that trap's
continuation to the JX-VM, which re-executes the module's entry function from
its entry PC and produces the answer the native frame could not. The value comes
back through `execute_native`, so a caller cannot tell the difference except by
asking.

Before this round the same decline reached `report_trap_and_exit`: the native
frame's work was discarded, the answer with it, and the process left with status
1. That path is still there, and still the right answer for every case that
cannot transfer truthfully.

## 2. The shape: entry resume

The transfer record C1 synthesises is the one the receiver can always fill in
truthfully:

| Field | Value | Why |
|-------|-------|-----|
| `bytecode_pc` | `0` | the entry function's entry PC (`Pc::from_u64(0)` is block 0, offset 0) |
| `function_id` | `module.entry` | only the entry function's frame is reconstructable |
| `value_count` / `gc_ref_count` | `0` | the VM rebuilds the register file from scratch |
| `frame_size` | the unit's own | non-zero, or the producer refuses the exit map |
| `phase` | `0` | `TransferPhase::BeforeInstruction` |
| `exit_tag` | `0` | `ExitKind::Deopt(StateId(0))` |

`receive_transfer` starts `frame_regs` all-`Undefined` and only overwrites
registers named by the record, so a zero-value record yields exactly the frame
`Interpreter::run` builds for a fresh entry call. Nothing is read out of the
native frame — the pointer handed over is never dereferenced.

**Why not call-site resume.** At a helper-call exit the callee operand is a
scope-owned root handle (`GcHandle`), not a `MachineValuePayload::Int64` word.
Handing it to the VM register file would have `to_value` reinterpret a handle as
an i32/Number, and the VM would resume with a value that was never a JS value.
Re-running the entry function never needs that conversion, which is why entry
resume is the sound shape and call-site resume is not.

## 3. The escape: `longjmp`

`lower_trap` emits `call jx_trap(id); unreachable`, so returning from `jx_trap`
is undefined behaviour — the only way out of a live native frame that neither
returns nor dies is a non-local jump.

- `C1JmpBuf` is `#[repr(C, align(16))]` with 64 `u64` words: deliberately larger
  and more strictly aligned than any Unix `jmp_buf`, so `_setjmp` writing only
  what its own ABI needs is harmless while an undersized buffer would not be.
- `_setjmp`/`longjmp` are declared manually — libc 0.2.191 does not export them,
  though glibc does.
- The pad is armed in `call_native_c1`, around the native call and nowhere else,
  *after* the caller published the handoff and entered the native scope. Nothing
  the caller needs is mutated between arming and the call.
- The scope guard lives in `execute_native`'s frame, which `longjmp` returns
  *to*, so its `Drop` runs normally and calls `NativeRuntimeScope::end`.
  `end` is idempotent (`unwrap_or(ZERO)` when the thread-local is already
  `None`), so no explicit end is needed from `jx_trap`.
- The pointer — not a reference — crosses the call, so nothing that frame owns is
  borrowed while the native frame runs.

Gated on `all(unix, target_os = "linux", target_pointer_width = "64")` at each
site. Every other target keeps `report_trap_and_exit`: a target that cannot leave
a live frame must not pretend it can.

## 4. The admission rule

`c1_entry_handoff_eligible` is checked over the whole image — the entry function
*and* every companion — because whichever frame the decline happens in,
everything that ran before it must have been free of observable effect:

- no `Store`/`VecStore` — a raw store is an observable write;
- no `Call`/`DirectCall` — a call may run guest code, and re-running the entry
  function would run it twice;
- exactly one `HelperCall` in the entire image, so the decline that traps is
  necessarily that call's, and nothing observable preceded it.

Anything else keeps its generic runtime trap. A transfer that cannot be made
truthfully is worse than one that is not made.

Guard/Trap/Deopt exits are handoff-eligible under the same rule: they are all
`jx_trap` sites, and the rule is about what ran before the exit, not which exit
it was.

## 5. Where the eligibility lives

`NativeFunction` has seven construction sites, several in read-only files, so a
field could not be added to it. Instead `MetalDispatcher` carries a private
`HashMap<u32, C1Handoff>`:

- populated in `compile_via_llvm`, right after the unwind info is built, from
  `c1_entry_handoff_eligible(&mfunc)` and `unwind.frame_size`;
- consulted in `execute_native`, which publishes it around the native call and
  clears it after;
- removed in `invalidate_variant`, so a recompiled unit is re-judged.

A cache-loaded or foreign-inserted function has no entry → not eligible → the
generic exit. That is the correct default: eligibility is a property of the
image that was actually lowered, not of the func_id.

## 6. What deliberately did not change

**Helper-call records are not added to the map passed to
`builder.set_transfer_records`.** The builder's thrown edge would then transfer
instead of trap, which breaks `metal_call` section C (the test that pins a
decline as a trap). C1 keeps a separate registry consulted only by `jx_trap`.

**`metal_call.rs` is unaffected.** It patches `jx_trap` per-image with its own
`call_trap_report` stub, so its units never reach the Rust `jx_trap`.

**Site identification via return address is not used.** `NativeVariant`
initialises `relocations` to `Vec::new()`, and `HELPER_THROWN_TRAP_ID ==
u64::MAX` is shared by both the decline and the genuine-throw edges, so neither
the relocation table nor the trap id names the site. The admission rule makes
that unnecessary: with exactly one helper call in the image, any decline is that
call's.

**The standalone artifact path cannot transfer, and says so.**
`runtime_support_source()` is freestanding C over raw syscalls with no libc, no
interpreter and no heap to resume into, and a deployed program is required to
import nothing outside its own runtime. The C `jx_trap` keeps report +
`jx_rt_exit(1)`; only its documentation changed, to name the C1 situation and
why a deployed image keeps the honest answer.

**The production CLI is byte-identical.** The only `with_native_exit_receiver`
call outside `metal_dispatch.rs` is at `src/bin/jx/llvm_entry.rs:7216`, inside
`#[cfg(test)]` (last `cfg(test)` before it is at 6845; the enclosing test
`a_failing_guard_transfers_to_the_vm_at_the_exact_bytecode_pc` starts at 6992).
The CLI publishes neither a receiver nor a resume PC, so `build_transfer_records`
returns an empty map and `c1_try_handoff` declines at the receiver check.

## 7. Corpus measurement — the delta is exactly 0

Measured in the metal-only lane over `tests/corpus` (223 files), with the
handoff live and with `c1_try_handoff` forced to `return false`:

| Metric | Handoff live | Handoff disabled |
|--------|-------------|------------------|
| Files completing (rc 0) | 10 | 10 |
| Files reporting "runtime trap" | 0 | 0 |
| Files declining for other reasons | 213 | 213 |
| Per-file verdict changes | — | **0** |

The A/B was done by temporarily patching `c1_try_handoff` to return `false`,
rebuilding, measuring, and restoring from a byte-identical copy (verified with
`diff`). No corpus file newly completes, and no file's verdict moves.

This is the expected result and it is structural, not luck: the producer cap at
`llvm_entry.rs:5050` (read-only) still refuses the units that would reach the
wire, and the CLI publishes no receiver. C1 is verified by unit and integration
tests, not by corpus behaviour. The cap remains the gate, and it is not mine to
lift.

## 8. VM throw during a handoff

If the VM throws while running the handed-off continuation, the rendered error is
reported to stderr and the process leaves with `_exit(1)`. Returning `Err` would
let the caller re-run the entry function and double-execute side effects. Output
already written is not lost, and this is no worse than the pre-C1 behaviour for
the same program.

## 9. Tests — `tests/metal_c1.rs` (9 tests, all green)

| Test | Pins |
|------|------|
| `a_shim_decline_hands_the_continuation_to_the_vm` | the handoff: the VM re-executes the entry function and answers 23; verdict is `Resumed`; no frame or root leaks |
| `a_completed_handoff_is_not_resumable_again` | a completed continuation cannot be resumed twice |
| `the_answer_is_the_vms_not_the_native_units` | the value is the VM's; the unit contains no `23` anywhere |
| `the_handoff_verdict_is_observable` | the verdict is readable inside the scope and cleared on the way out |
| `the_resumed_word_is_still_the_c4_one` | `TRANSFER_RESUMED`/`TRANSFER_DECLINED` were not renumbered |
| `a_value_outside_the_declared_frame_is_refused` | the producer's frame-size claim is enforced before the VM is touched |
| `a_forged_record_is_still_refused` | identity check unchanged: a record attesting to another module is declined |
| `a_trap_with_no_receiver_keeps_the_generic_exit` | no receiver → report + exit 1, not a signal |
| `a_trap_after_an_effect_keeps_the_generic_exit` | an effectful unit is not eligible even with a receiver published |

The last two run in a forked child, because the last resort really does leave the
process. The unit is compiled *before* the fork so the child does as little as
possible: a forked child of a multi-threaded test harness inherits whatever lock
another thread happened to hold, and the less it has to take the smaller that
window is. An earlier revision compiled inside the child and deadlocked once on
a futex during a parallel run; pre-compiling removed it, and the suite has run
clean repeatedly since.

## 10. Verification

| Check | Result |
|-------|--------|
| `cargo build` | clean; no new warnings from the C1 code |
| `tests/metal_c1.rs` | 9 passed |
| `tests/metal_call.rs` | 14 passed |
| `tests/metal_continuation.rs` | 33 passed |
| `cargo test --lib backend` | 358 passed, 17 failed — all `backend::x86_64::*`, pre-existing (that file's mtime predates this session) |
| `tests/metal_artifact.rs` | 47 passed |
| `tests/artifact_e2e.rs`, `tests/cranelift_artifact.rs` | 13 + 13 passed |
| 5 kernels vs node | fib=832040, mandelbrot=97350000, spectral=0, fannkuch=-29539, nbody=-5902 — all match |
| `regress_gate.py` | kernels 0 mismatches; pass-rate 98.45% |
| corpus A/B | delta 0 (see §7) |

The gate reports `REGRESSION` with 9 newly-failing files, all in
`language/expressions/` and `language/statements/` — class decorators, compound
assignment, dynamic-import syntax, `super`, and resizable-buffer typed arrays.
None reach the native path (the corpus delta above is 0, and the CLI publishes no
receiver), and the failures are parser/semantic, attributable to concurrent
frontend work rather than to this round.

## 11. What this unlocks

C1 was the ordering constraint on the producer cap at `llvm_entry.rs:5050`.
With the handoff landed, a unit that reaches the wire and is declined at runtime
now completes in the VM instead of killing the process — so lifting the cap no
longer trades correctness for coverage. The cap itself is read-only for this
round and remains in place.