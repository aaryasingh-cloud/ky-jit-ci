# do-while back-edge miscompile — fix and verification

Date: 2026-11-25/26
Files owned: `src/backend/x86_64.rs` (only file edited), `src/ssa/braun.rs`
(owned but unchanged — the SSA construction was correct; the defect was purely
in the backend's condition-flags tracking).
Status: **fixed and verified**; 7 new native-path regression tests added.

## 1. Symptom

Every compiled `do { ... } while (cond)` ran its body exactly once.

```
var s=0; var i=0; do { s+=i; i++; } while (i<10); print(s);
```

Expected `45`. Pre-fix binary printed `0` (the single body pass leaves `s = 0 + 0 = 0`).
The integration case `cs_740` (`let n=0; do { n=n+1; } while (n<3); print(n);`,
`tests/final_net.rs:1159`, host test `crashsweep_control_flow`) printed `1` instead of `3`.

## 2. Root cause

A do-while latch is the only block whose back edge is a **conditional** `Branch`:
the condition is evaluated in the latch, so the compare and the terminator live
in the same block — and the back-edge GC safepoint poll is emitted between them
(`emit_block`, ~`:10749`).

Two fusion paths could consume the compare's condition flags:

1. **Planned fusion** (`fused_cmp_for`) — already disabled on back-edge blocks
   (`let plan = if back_edge { None } else { self.fused_cmp_for(i); }`).
2. **Opportunistic fusion** in the `Branch` terminator (~`:12694`), which reads
   `self.flags` if it is still populated.

The poll is *not* an `Op`, so the op-level flag invalidation (`self.flags = None;`
in `emit_op`, `:12149`) never saw it. The terminator therefore emitted a bare
`jne` on the flags left by the poll's `cmpq $0,(%rax)`. With the GC flag word
zero in normal operation that compare sets ZF, so the back edge was never taken.

Disassembly proof (pre-fix): `setne/movzbq` materialised the `i32ne`, then
`cmpq $0,(%rax)` at `0x4043ed`, then a bare `jne` at `0x404430` branching on the
poll's flags.

## 3. Fix

Invalidate the flags tracking **at the site that destroys them** — the top of
`emit_gc_poll` (`:10633`):

```rust
// The poll's fast path is `cmpq $0,(%rax)`, which clobbers the condition
// flags. Invalidate the flags tracking here — at the site that destroys
// them — so no compare can fuse across a poll: ...
self.flags = None;
```

This covers all three poll sites (function entry, allocation, back edge)
uniformly and closes both fusion paths on back-edge blocks. The comment at
`emit_block` (~`:10749`) now documents both paths.

**GC contract respected**: the poll itself is never removed or moved — it is a
required safepoint (`src/gc/safepoints.rs`). Only the stale flags tracking is
dropped, costing the terminator one `test` on do-while latches only
(`self.flags` is read only by the `Branch` terminator). Post-fix disassembly
confirms the poll is intact and the `jne` now reads a fresh
`test %rdx,%rdx` on the materialised condition.

### 3.1 Second fix — the slow path must spill the latch condition

The flags fix above makes the latch terminator **re-test** the condition from
its register home (`test c, c`) instead of fusing onto the poll's flags. That
exposed a second, latent defect: the latch condition is **block-local**, and a
`Branch`'s condition is deliberately dropped by `visit_op_operands` (its
edge-args arm wins — see `x86_64.rs:4432`), so `op_uses` and the liveness sets
never name it. The back-edge poll's spill set is `live_before_op`, which is
built from those sets — so the condition was **absent from the poll's save
list**. On the fast path (flag word zero) nothing reads a clobbered register, so
this was invisible; but with a GC cycle in flight every poll takes the stub's
slow path, which clobbers caller-saved registers, and the re-tested condition
came back as garbage. The back edge then branched on that garbage — under load
one do-while ran its body **twice** instead of once (`left: 2, right: 1`), a
rare (~1-in-N full-module runs) flake in
`do_while_with_immediately_false_condition_runs_the_body_once`.

Fix: `live_before_op` now adds the `Branch` condition to the live set it
returns (`x86_64.rs`, in the backward walk):

```rust
if let Op::Branch { cond, .. } = op {
    live_before.push(gvreg_of(i, *cond));
}
```

This is the correct home for the fix: the condition *is* live before the
terminator (the terminator reads it), so `live_before_op` was simply
under-reporting. It feeds **only the three safepoint slow paths** (the back-edge
poll + the two mid-block allocation polls — `live_before_op`'s only callers,
`:10800`/`:12641`/`:12677`), never the register allocator — so allocation and
the pinned spill counts (`kernel_spill_counts_are_pinned`) are unchanged, and
the fast path is byte-identical (the save/restore lives inside the `flag != 0`
branch). The walk runs from the block's terminator down to the op, so the two
**allocation** polls get the same correction for free: a block ending in a
conditional `Branch` with an allocation before it had the identical latent bug
(its condition was clobbered by the allocation slow path), and that is now
covered too. A `while`/`for` loop cannot catch the back-edge half of this: its
condition sits in the header *before* the poll and its back edge is an
unconditional `Jump` (see `countdown_function`).

## 4. New tests (`#[cfg(test)]`, native path, `backend::x86_64::tests`)

| Test | Pins |
|------|------|
| `do_while_int_condition_runs_the_body_until_it_fails` | the repro shape, limit as argument (45 / 3 / 0); also asserts the back-edge poll survives (`imm64_count` of `JX_GC_POLL_FLAG` ≥ 1) |
| `do_while_with_immediately_false_condition_runs_the_body_once` | body-runs-once semantics that *is* correct (1) |
| `do_while_float_condition_runs_the_body_until_it_fails` | the F64 fuse path (`F64Lt` → `i32ne` → branch) |
| `do_while_variable_condition_runs_the_body_until_it_fails` | condition carried as a block parameter |
| `nested_do_while_runs_both_loops_to_completion` | two poll-bearing latches (12) |
| `do_while_with_continue_reaches_the_latch_from_both_paths` | latch reached from two blocks (15) |
| `do_while_with_break_leaves_from_the_body` | non-breaking passes still loop (10) |
| `gc_poll_slow_path_preserves_the_do_while_latch_condition` | **deterministic** slow-path pin: registers a heap + forces a major cycle (flag non-zero → every poll takes the stub), runs the latch 64× and asserts the sum (2016). Before the §3.1 fix the block-local condition is clobbered and the trip count is wrong |

**Bug-pinning proof**: with the one-liner temporarily reverted, 6 of the 7 fail
(only the body-runs-once case passes, because its correct answer coincides with
the bug's). All 7 pass with the fix.

**Shared-state note**: `JX_GC_POLL_FLAG` and the trap slot are process-global,
and other tests in this module register a heap and force the flag non-zero for
the duration of their own run (e.g.
`gc_poll_fires_and_drives_the_handshake_during_a_major_cycle`). An overlapping
poll then takes the stub's slow path on the test's thread, which can leave a
trap recorded by a *different* test. The value assertions are immune (the slow
path preserves register-homed values — that is what
`gc_poll_slow_path_preserves_live_register_values` pins), so each test snapshots
the flag on entry and only asserts `last_trap() == None` when the machine was
quiet. Without that guard one test flaked roughly 1-in-N full-module runs.

**Second shared-state hazard (found while pinning §3.1)**: the same globals
also race the *"the stub ran"* half of the GC tests. Each such test forces the
flag non-zero, runs once, and asserts the poll count increased
(`after > before`); but a sibling test's cleanup
(`jx_gc_unregister_heap` + `jx_gc_note_marking(false)`) can clear the flag
mid-run, so the single attempt sees the fast path only and the count does not
move. This was pre-existing and rare with two such tests; adding the §4 latch
test as a third participant raised it to ~40% of full-module runs (observed in
`gc_poll_fires_and_drives_the_handshake_during_a_major_cycle` and
`gc_poll_slow_path_preserves_live_register_values`). All three now **re-arm the
flag immediately before each attempt and retry up to 8×**, asserting the value
on every attempt (the real pin — it holds on both paths) and that the slow path
ran at least once across the retries. No assertion was weakened or removed.
Result: 12/12 consecutive full-module runs land on exactly the 14 pre-existing
`simd::*` failures, with zero do-while/GC-latch failures.

## 5. Verification results

### Controlled before/after (identical source except the one-liner)

Two binaries built from the same tree: `…/cargo-target/debug/jx` (fixed) and
`…/cargo-target-nofix/debug/jx` (one-liner reverted).

| Check | Pre-fix | Fixed |
|-------|---------|-------|
| repro `do { s+=i; i++; } while (i<10)` | `0` | `45` |
| `cs_740` | `1` | `3` |
| `cs_741` (continue + break in do-while) | `1` | `5` |
| `crashsweep_control_flow` case set (12 run directly) | 10 pass / 2 fail | 12 pass / 0 fail |
| test262 gate (`regress_gate.py`) | 1031 PASS / 69 FAIL | 1031 PASS / 69 FAIL — **byte-identical result sets** |
| 5 kernel checksums | all correct | all correct |

The gate's 8 "newly-failing" entries (vs the 2026-11-21 baseline) are
**identical in both binaries** — they come from other agents' VM work committed
since the baseline (iterator-close, dynamic-import, class spread, `yield*`),
not from this change.

### End-to-end variants (jx vs JS semantics)

`do n<3`→3, `do n!=3`→3, float condition→3, variable condition→3, print inside→3,
sum 0..9→45, `while` control→2, `for` control→2, continue→15, break→10,
nested→12. All correct.

### Kernel checksums (hard constraint — unchanged)

Re-verified on a **clean rebuild of the final tree** (binary md5
`c3bb3ecd18954bbde943541eca6b42e0`, build exit 0):

```
fib=832040  mandelbrot=97350000  spectral=0  fannkuch=-29539  nbody=-5902
```

### Kernel ratios vs node (best-of-3 wall time)

| kernel | jx | node | ratio |
|--------|-----|------|-------|
| fib | 0.017s | 0.032s | 0.52x |
| mandelbrot | 0.308s | 0.335s | 0.92x |
| spectral | 0.018s | 0.038s | 0.48x |
| fannkuch | 0.044s | 0.040s | 1.08x |
| nbody | 0.038s | 0.040s | 0.95x |

Consistent with the pre-change reference (mandelbrot ~0.93x, fannkuch ~1.0x).
The §3.1 fix only adds a register to the safepoint **slow-path** spill sets (the
save/restore sits inside the `flag != 0` branch), so the fast path is
byte-identical and these ratios are unaffected by construction.

Re-measured after the final rebuild (binary md5 `9fc6772c…`, which by then also
carried other agents' concurrent edits — the checksums above still hold on it):
fib 0.53x, mandelbrot 0.93x, spectral 0.42x, fannkuch 1.09x, nbody 0.91x —
the same numbers within run-to-run noise.

### Test suites

Final run on the clean rebuild (md5 above):

- `cargo test --lib backend::x86_64`: 95 passed, 14 failed — all 14 are
  `backend::x86_64::simd::*` (SPP agent's domain), proven pre-existing by
  stashing this change (same 14 fail without it; the +8 passes are the new
  tests). **Stability: 22/22 consecutive full-module runs land on exactly
  those 14** (12 measured during development + 10 in the final sweep) — zero
  do-while / GC-latch failures (see the shared-state note in §4 for the retry
  hardening that made this deterministic).
- `cargo test --lib do_while`: 11 passed, 1 failed — the 1 is
  `lower::semantic_to_bytecode::tests::do_while_emits_body_cond_poll_back_edge_and_runs`,
  a **frontend parser rejection** in the bytecode-VM lowering path
  (`parse rejected "...": 1:45: Illegal return statement`, another agent's
  file); it never reaches native codegen. All 8 of this change's tests pass.
  (Three `vm::taxonomy::source_do_while_*` failures present earlier in the
  session were fixed by their owner mid-verification.)
- `kernel_spill_counts_are_pinned` / `kernel_spill_report`: 2 passed, 0 failed
  (no spill-count regression).
- `final_net`: 24 passed / 3 failed — the 3 (`clean_rejections_never_signal_a/b`,
  `hunt_print`) are parse-rejection and object-printing gaps in the
  frontend/VM domain, identical pre- and post-change.
- `crashes`: 7 passed / 2 failed — identical failure set pre- and post-change.
- `regressions`: 16 passed / 22 failed — identical failure set pre- and
  post-change (verified name-by-name with `diff`).

### Second-fix revert proof (§3.1)

Built with **only** the `live_before_op` `Op::Branch` push removed (both fixes'
source otherwise identical) in a private target dir
(`/mnt/temp/cargo-target-nofix`, so the shared dir never sees a reverted tree):

| Check | Without §3.1 | With §3.1 |
|-------|--------------|-----------|
| `gc_poll_slow_path_preserves_the_do_while_latch_condition` | **does not terminate** — the block-local condition is absent from the poll's spill set, so the stub's slow path clobbers it on *every* poll; the re-tested condition comes back garbage-true and the latch spins forever (bounded run: `exit=137 elapsed=90s`, i.e. SIGKILL at the cap; an earlier unbounded attempt spun 32 min at 99% CPU before being killed) | passes — sum 2016 exact, slow path exercised, returns in milliseconds |

Non-termination rather than a wrong answer is the expected shape of this bug
under a *forced* slow path: the earlier natural-load flake
(`left: 2, right: 1`) clobbered the condition on a single poll, so the loop
still exited — just with the wrong trip count.

## 6. Process notes

- Another agent's checkpoint commit `9045bc5` captured this fix into HEAD before
  the tests were added; the working tree is HEAD + the 8 tests (+ the §3.1 fix).
- The shared target dir `/mnt/temp/cargo-target` was briefly rebuilt from a
  reverted tree by a concurrent build; the fixed binary was rebuilt and
  re-verified afterwards. Lesson: baseline builds must use a private target dir.
- `src/vm/ops_iter.rs` / `src/vm/interpreter.rs` have been mid-edit (broken lib)
  for an extended period; cargo-based suites were re-run automatically once the
  lib compiles again (see the verification loop log).
- The §3.1 revert-proof's first attempt hung instead of failing (see §5): the
  reverted latch never terminates, so the proof now runs the test under
  `timeout -s KILL 90` and treats a kill at the cap as the demonstration. The
  revert window is guarded by a `trap ... EXIT` restore plus an
  `ensure_fixed` check at every phase boundary, so the tree is never left
  reverted.
- Other agents' mid-edit breaks hit during verification (`interpreter.rs`
  `str_as_str`, `runtime/buffer.rs` `SharedBacking`/`shared`); all retried per
  the build-break protocol. Neither file is in this change's ownership. The
  buffer.rs break was waited out (~10 min) and every number in §5 comes from
  the subsequent clean rebuild (md5 `c3bb3ecd…`), not from a stale binary.
- Nothing is committed: the working tree is HEAD `9045bc5` + this change
  (`src/backend/x86_64.rs` only). HEAD alone does not compile — other agents'
  uncommitted edits are part of the buildable state — so a commit now would
  capture a broken tree.