# Round 65 — the producer slot cap is lifted (Round 63's ordering constraint, discharged)

Date: 2026-12-03
Owner: agent 3 (Metal / native path)
Files touched: `src/bin/jx/llvm_entry.rs`, `src/bin/jx.rs` (metal block only, user-granted), `tests/metal_bench.rs`

## 1. What landed

The cap at `llvm_entry.rs:5050` is gone. It read
`if args.len() + 2 > RUNTIME_HELPER_MAX_ARGS` — the *Round-61 inline*
convention, where a call's arguments were pushed into the fixed argument block
alongside the callee and `this`. Round 62 made the builder variadic
(`helper_wire_arity(CallFunction) == (2, true)`: two fixed slots, a two-slot
tail header of `argc` + args pointer, and the call's own arguments in a separate
caller-owned alloca), so the old check no longer described the wire. It simply
refused every indirect call wider than four arguments.

The producer now bounds the two things the row actually owns:

| Bound | Value | Read from |
|-------|-------|-----------|
| the header (2 fixed + 2 tail-header slots) | `RUNTIME_HELPER_MAX_ARGS` | the same table the builder reads |
| the tail buffer (2 slots per argument) | `MAX_STACK_BUF_ELEMS` (8192) | the existing precedent for a private stack alloca |

The arity is read from `helper_wire_arity` rather than restated, so the
producer and the builder cannot drift. Three defensive declines guard the day
the table changes, and each names what it found:

- `CallFunction declares no wire arity`
- `CallFunction is not the variadic call row`
- `helper call header exceeds the argument block`

The tail-buffer bound is read with **saturating** arithmetic and checked
*before* the argument vector is sized, so a pathological arity declines — it
cannot overflow the check that refuses it, and it cannot reach an addition that
panics. The decline is `helper call argument buffer exceeds the stack-slot cap`.

## 2. The C1 receiver is wired into the CLI

Round 63 landed the handoff but the CLI published no receiver, so an admitted
unit's runtime decline still killed the process. With the user's grant of the
metal-only block in `src/bin/jx.rs`:

- `metal_enter()` sits after `native_declined` and returns
  `Result<Option<(Value, TransferVerdict)>, String>`.
- The metal block builds a bytecode receiver module (`frontend::parse` →
  `BytecodeLowerer::lower_program` → `vm::verify_module`), publishes
  `with_native_exit_receiver` around `metal_enter`, and reads the verdict
  *inside* the closure (the scope's guard clears it on the way out, so reading
  it after can only ever report `None`).
- On `TransferVerdict::Resumed` it mirrors the VM tier's echo
  (`if !vm.printed && !matches!(value, Value::Undefined)` →
  `vm.format_completion`) and reports `JX-C1-HANDOFF: resumed`.
- `Ok(None)` falls through to the existing post-block code; `MetalOnly` still
  hard-errors on a prepare failure.

The bytecode↔MSSA resume PC is deliberately left unset: the two frontends are
independent, so there is no truthful per-guard PC, no C4 records, and the
emitted image is unchanged. C1 resumes the entry function from its entry PC,
which needs neither.

## 3. A source-level C1-eligible wide indirect call exists

The earlier conclusion — that no source program can be simultaneously
legacy-lowerable, metal-admitting and C1-eligible with a >4-argument indirect
call — was **wrong**, and the reason is the settle loop at
`llvm_entry.rs:6283-6287`: a companion that cannot be built is dropped from
`sigs`, and `:5003-5006` only emits a `DirectCall` when the callee's fid is in
`sigs`. So a call to a **non-admittable** function degrades to the
`CallFunction` runtime-helper row — a genuine indirect call, in `<main>`, with
no other call in the image:

```js
function weird(o){ return o.x; }
weird(1,2,3,4,5);
7
```

`weird` is non-admittable (a property load), so the unit is admitted, the call
reaches the wire, the shim declines, and C1 hands the continuation to the VM:

```
$ jx --tier=metal-only y1.js
JX-BACKEND: llvm21-metal
JX-TIER-ENTER: compiled
7
JX-C1-HANDOFF: resumed
JX-TIER: compiled        # exit 0
```

Five and six arguments both work; `--tier=vm-only` prints the same `7`. `node`
has no `print`, so the oracle is the VM — and the program's value is its
completion, `7`, which `node` agrees on (`console.log(7)` → `7`).

## 4. Corpus measurement — the delta is exactly 0

`--tier=metal-only`, from the ir root, against the final binary
(md5 `9e6bf96244829faf22b2e6ed57fb9ce9`):

| Corpus | completed | legacy-ssa-gate | other-decline | cap-blocked |
|--------|-----------|-----------------|---------------|-------------|
| 223-file, before | 10 | 51 | 162 | 0 |
| 223-file, after | 10 | 51 | 162 | 0 |
| 60-shape, before | 0 | 27 | 33 | 0 |
| 60-shape, after | 0 | 27 | 33 | 0 |

Per-file diff is empty in both directions. The lift admits nothing new in the
corpus: no corpus program reaches the producer with an indirect call at all —
the legacy SSA gate refuses them first (`indirect call on a value whose type is
not statically known`), which is the 51 + 27 above.

*Re-verified after a relink:* `src/ir/pcssa/spp_adapter.rs` (another agent's
file) changed at 02:57, after the first measurement, so the whole sweep —
kernels, corpus, suite, gate — was re-run against the rebuilt binary. Every
number above is from that second run; the md5 is recorded next to it.

## 5. Kernels — unchanged

| Kernel | Checksum | Expected | Metal |
|--------|----------|----------|-------|
| fib | 832040 | 832040 | admitted, 56 ms |
| mandelbrot | 97350000 | 97350000 | admitted, 817 ms |
| spectral | 0 | 0 | declined (interval analysis) |
| fannkuch | -29539 | -29539 | declined (legacy lowering) |
| nbody | -5902 | -5902 | declined (legacy lowering) |

`regress_gate.py` reports `kernel mismatches: 0` and an unchanged binary hash
across the run.

## 6. The boundary, measured

The tail-buffer bound is 8192 slots at 2 per argument, so **4096 arguments are
admitted and 4097 are refused**:

| argc | result |
|------|--------|
| 4096 | admitted, completes through the C1 handoff, prints `7` (19.6 s — compile-bound, not in the suite) |
| 4097 | `helper call argument buffer exceeds the stack-slot cap`, exit 1, no output |
| 5000 | same clean decline, 862 ms |

The 5000-argument case is in the suite; the 4096-argument admission is pinned
by the unit test in §8 and measured here.

## 7. One honest behaviour change

A wide indirect call in an image that is **not** C1-eligible now traps instead
of falling back to the VM:

```js
function a1(p,q,r,s,t){return p;} function a2(p,q,r,s,t){return q;}
function pick(n){ var f=a1; if(n){f=a2;} f(1,2,3,4,5); return 7; }
print(pick(0));
```

`<main>` direct-calls `pick` and helper-calls `print`, so the image has two
helper calls and C1 refuses it; the call fails closed at the shim's sentinel
trap (exit 1, `runtime trap 18446744073709551615`). Before the lift this shape
declined at the cap and the default tier answered `7`. This is **not new
behaviour** — the four-argument version of the same program (`i4.js`) already
trapped, because the cap never applied to it. The lift makes >4 arguments
behave exactly as ≤4 already did, and the corpus delta above is 0, so no
measured program is affected. The VM still answers `7` for both.

## 8. Tests

`src/bin/jx/llvm_entry.rs` — `mod wide_indirect_call_tests` (3 tests, green):

- `the_call_function_row_is_variadic_and_its_header_fits_the_block` — pins the
  wire-table invariants the three defensive declines guard, so a drift fails
  here naming the table instead of silently truncating a wire.
- `a_five_argument_indirect_call_is_admitted_by_the_producer` — a hand-built
  five-argument indirect call (constant callee, so not a `FuncAddr`) is
  admitted by `prepare`.
- `the_tail_buffer_bound_is_saturating_and_exclusive` — the boundary arity is
  admitted, one past it is refused, and `usize::MAX` saturates to
  over-the-cap instead of wrapping.

`tests/metal_bench.rs` — `mod kernel_admission` (3 new tests, green):

- `a_wide_indirect_call_completes_through_the_c1_handoff` — the §3 shape at 5
  and 6 arguments: exit 0, `JX-C1-HANDOFF: resumed`, stdout `7`, VM agrees.
- `a_huge_argc_indirect_call_declines_cleanly` — 5000 arguments: exit 1 (not a
  signal), the stack-slot-cap diagnostic, no output.
- `a_wide_indirect_call_in_a_callee_is_admitted_rather_than_refused_by_the_cap`
  — the §7 shape: `JX-TIER-ENTER: compiled`, no `Metal scalar bridge:` decline,
  exit 1 (fail closed, not a crash), VM answers `7`.

One test-expectation fix in the same file, not a weakening:
`kernels_the_bridge_declines_fall_back_without_a_crash` asserted that every
declined kernel declines with a `Metal scalar bridge:` diagnostic.
`fannkuch` and `nbody` are refused *earlier*, by the legacy SSA lowering
(`try`/`throw`-adjacent soundness refusals in `src/lower/`, another agent's
domain), so the assertion named a stage those kernels never reach. It now
accepts a diagnostic from either gate — both are the same fail-closed refusal
before native entry — while the soundness checks (exit 1 and not a signal, no
output) are untouched.

## 9. Verification

| Check | Result |
|-------|--------|
| build | clean, 2 m 49 s, warnings only from `spp_bridge.rs` |
| `cargo test --bin jx wide_indirect_call` | 3 passed |
| `cargo test --bin jx` | 50 passed, 1 failed — `eshost_error_tests` (foreign, §10) |
| `cargo test --test metal_bench` | 14 passed, 1 ignored, serial (111 s). The two fib tests time out at 120 s under this box's load — 14.8 on 12 cores — and pass serially |
| `cargo test --test llvm_exec` | 26 passed |
| `cargo test --lib backend::mssa` | 80 passed |
| `cargo test --lib backend::metal_dispatch` | 40 passed |
| `cargo test --lib backend` | 368 passed, 17 failed — all `x86_64::simd`/spill (foreign, §10) |
| 5 kernels vs node | all match (§5) |
| `regress_gate.py` | PASS=1091/1100 (99.18%), kernels 0 mismatches, binary hash unchanged across the run, 3 newly-passing, 1 newly-failing (foreign, §10) |
| corpus A/B | delta 0, both corpora, final binary (§4) |

## 10. Foreign reds (not this round's, not this path)

- **17 lib failures in `backend::x86_64`** — `simd::*` (13), `kernel_spill_report`,
  `kernel_spill_counts_are_pinned`, `kernel_interference_graphs_are_chordal`,
  `temp_vec_probe`. `src/backend/x86_64.rs` is the SPP agent's domain.
- **`eshost_error_tests::final_jx_error_chain_matches_eshost_regex`** —
  `eshost_match` (`jx.rs:3689`) trims the start of a captured message but not
  the end, so it returns `"x is not a function "`. A string-parsing test in
  another agent's region of `jx.rs`; my change is ~2700 lines earlier in the
  metal block.
- **`regress_gate.py`'s one newly-failing file**,
  `language/expressions/super/call-proto-not-ctor.js` — a VM builtin bug,
  reproduced minimally and independent of the native path:
  `Object.setPrototypeOf(o, parseInt)` fails under `--tier=vm-only` with
  `TypeError: invalid Object.setPrototypeOf arguments` and succeeds under
  `--tier=reference-only`. The metal path declines that program at legacy
  lowering (`try`/`throw`) before the producer is reached, so the cap lift
  cannot be implicated. The gate's `REGRESSION` verdict is this file's.

## 11. What this unlocks

Round 63 left the cap as the ordering constraint: lifting it would have traded
correctness for coverage, because an admitted unit's runtime decline killed the
process. With the handoff landed *and* the receiver published by the CLI, a
wide indirect call now either completes in the VM (§3) or fails closed at the
trap (§7) — never silently. The next constraint on coverage is the legacy SSA
gate, which refuses every corpus indirect call before the producer sees it.