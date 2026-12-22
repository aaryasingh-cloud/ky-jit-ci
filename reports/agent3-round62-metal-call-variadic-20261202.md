# Round 62 — `jx_rt_call` variadic wire convention (2026-12-02)

Extends Round 61's `CallFunction` encoding from a fixed 2-slot block to the
**variadic convention the spec already declares**: two fixed slots plus an
unbounded tail of call arguments carried through a header (argc + args pointer).

## What landed

| Item | File | State |
|------|------|-------|
| `helper_wire_arity(id) -> Option<(usize, bool)>` | `src/backend/metal_dispatch.rs` :804 | `CallFunction => (2, true)`; wildcard `None` |
| `jx_rt_call` reads the tail header | `src/backend/metal_dispatch.rs` :1828 | declines a header that promises no buffer |
| Builder arity admission | `src/backend/llvm/builder.rs` :1305 | arity ≥ fixed for variadic rows |
| Tail-buffer emission | `src/backend/llvm/builder.rs` :1330+ | `alloca` of `2 * tail_len` words + GEP stores |
| Safepoint synthetic roots | `src/backend/llvm/builder.rs` :78–:95 | `HELPER_BLOCK_ROOT`, `HELPER_TAIL_ROOT` |
| Integration suite | `tests/metal_call.rs` | 11 → **14 tests**, all green |
| New lib tests | `metal_dispatch.rs`, `llvm/builder.rs` | 2 + 4, all green |

## 1. Why a pointer, not more slots

`RUNTIME_HELPER_MAX_ARGS = 6` bounds the *block*, and the block is a fixed-size
struct the emitter lays out statically:

```
{ [6 x i64] words, [6 x i64] tags, i64 argc, i64 ret, i64 ret_tag, i64 thrown, i64 thrown_tag }
```

A JS call is not bounded by 6. `f(a,b,c,d,e,f,g,h)` needs 10 slots. Round 61's
exact-arity check therefore refused every call with ≥ 1 argument — which is every
real call — and the refusal was a *clean compile-time decline*, so nothing ever
reached the shim.

The convention: **the block carries a 4-slot header, the tail lives in a
caller-owned buffer.**

| Slot | Kind | Meaning |
|------|------|---------|
| 0 | `Raw` | callee — a scope-owned root handle |
| 1 | `Tagged` | `this` |
| 2 | `Raw` | `tail_argc` — number of tail arguments |
| 3 | `Raw` | `tail_ptr` — address of the tail buffer, or null when `tail_argc == 0` |

`helper_arg_kinds` stays `&[Raw, Tagged]` — it describes the **fixed** slots only,
which is all a pure function of the enum variant can describe. The tail's shape
comes from the new `helper_wire_arity`, which returns `(fixed, variadic)`. The two
declarations are written next to each other and are checked against each other by
`test_helper_wire_arity_matches_the_pinned_family`.

The tail buffer mirrors `RuntimeHelperArgs`' word/tag layout (`2 * tail_len`
words), so a future C1 implementation reads it with the same code that reads the
host-side block.

## 2. Builder admission

`lower_helper_call` now resolves `helper_wire_arity` and refuses on exactly three
conditions, each with a distinct message:

| Condition | Message |
|-----------|---------|
| `args.len() < fixed` | *"wire encoding specifies {fixed} fixed argument slots, got {n}"* |
| `!variadic && args.len() != fixed` | *"wire encoding specifies {fixed} argument slots, got {n}"* |
| `variadic && fixed + 2 > MAX_ARGS` | the header itself does not fit |

The old capacity check (`args.len() > MAX_ARGS`) is **gone for variadic rows** —
that was the bug. A 7-argument call no longer fails with *"exceed the 6-slot
block"*; it compiles, and only the 4-slot header has to fit.

For an empty tail the builder stores a null pointer rather than emitting an
`alloca` (asserted by `test_builder_helper_call_emits_the_spec_abi`, which now
also asserts no `rt_tail_args` alloca exists).

## 3. Safepoint map

The tail buffer is caller-owned memory holding tagged words, so a GC that moves
during the call must trace it. The safepoint machine map records it as a second
synthetic root alongside the existing block root:

```rust
const HELPER_BLOCK_ROOT: MValueId = MValueId(u32::MAX);
const HELPER_TAIL_ROOT:  MValueId = MValueId(u32::MAX - 1);
```

`verify_machine_map_coverage` only checks that *required* values are covered, so
extra synthetic entries are safe — confirmed by the rewritten
`test_builder_helper_call_emits_the_variadic_tail_buffer`, which asserts both
roots are present for a 6-argument call and only the block root for an empty one.

## 4. The shim still declines — and the decline is now header-checked

`jx_rt_call` reads `tail_argc` from slot 2 and `tail_ptr` from slot 3 and refuses
a header that promises arguments with no buffer, **before** resolving the callee:

```rust
if tail_argc > 0 && tail_ptr == 0 { return JX_RT_FALLBACK; }
```

That ordering is what `a_the_tail_header_is_validated_before_the_callee` pins: a
malformed header declines with **0 counted fallbacks** (the check precedes
`run_in_scope`), while an addressed header with a live callee declines with **2**
(the C1 reason, counted). The two declines are distinguishable, so a future C1
implementation cannot silently start performing calls without a test noticing.

The shim never performs the call. No JS semantics, no nested frame, no stack map
over one — `spec/native_runtime_abi.md` §8 item 3.

## 5. Tests

### `tests/metal_call.rs` — 14 passed

| Section | Tests | What is pinned |
|---------|-------|----------------|
| A | 2 | Encoding pinned incl. `helper_wire_arity == Some((2, true))`; header validated before the callee |
| B | 5 | Undecodable `this`; short/absent block; live callee declines; null/stale handle; every tagged `this` reaches the same decline |
| C | 3 | Both backends decline a live callee identically; stale/null handles trap |
| D | 3 | Short call refused by **both** backends; variadic tail admitted by LLVM, refused by Cranelift; a 7-arg tail is no longer a capacity error |
| E | 1 | Tail widths 1/3/8 all pass the wire check and decline at execution |

Section E is the point of the round: widths that Round 61 refused at compile time
now compile and reach the shim, which declines. The unit's result is deliberately
dropped and it returns a constant, so a wrongly-completed call would report a
*return* — an observation that cannot be mistaken for a trap.

### Lib tests

- `test_helper_wire_arity_matches_the_pinned_family` — every row with a pinned
  encoding has a matching `(fixed, variadic)`, and `CallFunction` is the only
  variadic one.
- `test_jx_rt_call_declines_a_header_that_promises_no_buffer` — the new
  pre-callee header check.
- `test_builder_helper_call_emits_the_variadic_tail_buffer` — 6 args →
  `alloca i64, i64 8`, `rt_tail_args`/`rt_tail_argc`/`rt_tail_ptr` all present,
  both synthetic roots in the safepoint map.
- `test_builder_rejects_a_wider_call_to_a_fixed_helper` /
  `test_builder_rejects_a_short_call_to_a_variadic_helper` — the two refusal
  messages, with the exact text.

## 6. Cranelift divergence (read-only file, not fixed)

`src/backend/cranelift/builder.rs:2290` carries the same exact-arity check
(`kinds.len() != args.len()`) and is **read-only this round**. It therefore still
refuses every variadic `CallFunction`. This is pinned, not ignored:
`d_the_variadic_tail_is_admitted_by_llvm_and_refused_by_cranelift` compiles one
3-argument unit with both backends and asserts LLVM runs (and traps at the shim)
while Cranelift refuses with *"wire encoding specifies 2 argument slots, got 3"*.

The divergence is safe — a refusal is a clean decline — but it means Cranelift
cannot express the spec's declared encoding until that file is edited. It is the
single blocking edit for backend parity on this helper.

## 7. Corpus measurement — the wire-pass delta is 0, and why

Measured in the **metal-only lane** (a decline is a hard error whose text names the
reason, so per-file verdicts are observable) over the 1114-file corpus, before and
after the change:

| Metric | Baseline | Post-change |
|--------|----------|-------------|
| Files reaching the `CallFunction` wire check | **0** | **0** |
| Files emitting *"wire encoding specifies 2 argument slots"* | 0 | 0 |
| Files hitting the producer's `MAX_ARGS` cap | 0 | 0 |
| Files with an indirect-call decline | 88 | 88 |
| Files reaching the Metal scalar bridge | 10 | 10 |
| Per-file verdict changes | — | **0** (sorted diff is empty) |

The two measurements are **semantically identical**. No corpus file reaches the
wire check at all, for two independent reasons:

1. **The legacy SSA gate refuses first.** 88 files decline with *"indirect call on
   a value whose type is not statically known"* — before the Metal bridge runs.
2. **The producer caps the block.** `src/bin/jx/llvm_entry.rs:5050` (read-only)
   still refuses `args.len() + 2 > RUNTIME_HELPER_MAX_ARGS`, so even a call that
   reached the producer with ≥ 5 arguments would be refused there.

The 10 files that do reach the Metal scalar bridge decline for unrelated reasons
(interval analysis, `ConstUndefined`/`ConstNull`, entry admission, a
packed-object `AllocArray`, dynamic `Function`). None name the call wire.

**So the admission is real but currently unreachable from the CLI.** It is
verified by unit and integration tests, not by corpus behavior. The producer cap
is the remaining gate, and it is not mine to lift.

## 8. Finding: the admission widens the runtime-trap set

This is the part the round's framing got wrong, and it is reported rather than
buried.

The task assumed "admission-only; no runtime behavior change" because the shim
still declines. That holds for the shim. It does **not** hold for the observable
CLI behavior, because a builder decline and a shim decline are not the same event:

- **Builder decline** happens at compile time. No code is emitted, so the hybrid
  lane falls back to the VM and the program answers correctly.
- **Shim decline** happens at runtime. `src/backend/llvm/emit.rs:490` is explicit:
  *"A refusal is `JX_RT_FALLBACK`. The generated code turns that into a trap: the
  process reports and exits 1 rather than answering wrongly."* The
  trap-to-generic-path handoff that comment describes is the unwired C1
  continuation, so today the trap exits 1 and the program's output is lost.

Round 61 admitted exactly one arity — 2 slots, i.e. a call with **zero**
arguments. Every call with ≥ 1 argument declined at the builder and ran on the
VM. After this round those calls compile and trap.

Isolated with a baseline probe (the pre-change exact-arity check temporarily
restored, same binary otherwise, then reverted and rebuilt):

| Program | Slots | Pre-change | Post-change |
|---------|-------|------------|-------------|
| `callee()` → `[1]` | 2 | **rc=1, trap** | rc=1, trap (unchanged) |
| `callee(1)` → `[a]` | 3 | rc=0, correct | **rc=1, trap** |
| `callee(1,2,3)` | 5 | rc=0, correct | rc=0, correct |
| `callee(1..8)` | 10 | rc=0, correct | rc=0, correct |

The first row is the important one: **the trap path is pre-existing**, not
introduced here. A zero-argument indirect call to an allocating callee already
trapped before this round. What this round changes is *which arities reach that
path* — from zero-argument calls only, to all of them.

Scope of the widening, measured:

- **Corpus: 0 files** (§7 — the producer cap and the legacy gate block every
  corpus file before the wire check, before and after).
- **Prospective:** any program whose indirect call reaches the producer with
  ≥ 1 argument. Today that requires lifting `llvm_entry.rs:5050`.

**Required ordering, stated as a constraint on the next round:** the C1
callback-return protocol (nested frame + stack map + logical-state
reconstruction, `spec/native_runtime_abi.md` §8 item 3) must land **before** the
producer cap is lifted. Lifting the cap first converts a clean VM fallback into a
hard exit 1 for every such program. Until C1 lands, the producer cap is what
keeps the hybrid lane correct, and this round's admission is exercised only by
tests.

## 9. Verification

| Check | Result |
|-------|--------|
| `cargo build --bin jx` | green (1m 53s, 416 pre-existing warnings) |
| `cargo test --test metal_call` | **14 passed, 0 failed** |
| `cargo test --lib -- backend::metal_dispatch` | **40 passed, 0 failed** |
| `cargo test --lib -- backend::llvm` | **85 passed, 0 failed** |
| `cargo test --lib -- backend` | **355 passed, 17 failed** |
| Kernels | fib=832040, mandelbrot=97350000, spectral=0, fannkuch=-29539, nbody=-5902 — **all unchanged** |
| test262 gate (my binary) | PASS=1070–1073 (97.3–97.6%), 0 kernel mismatches |
| Corpus wire-pass delta | **0 files** (§7) |

### The 17 lib failures are not mine

All 17 are `backend::x86_64::*` (3 + 14 `simd`) — the documented pre-existing reds
from another agent's WIP. Nothing in `backend::llvm::*`,
`backend::cranelift::*`, or `backend::metal_dispatch::*` fails.

### test262 gate — REGRESSION verdict, none of it mine

The gate reports `VERDICT: REGRESSION` with 19–22 newly-failing tests, but the
count is **not stable across runs** (22, then 19, then 19; PASS 1070 → 1073) —
other agents are landing VM/frontend work in the shared tree between runs. Every
newly-failing test was inspected individually and all are **VM-level failures
after a native decline**:

- `TypeError: Undefined is not a function`, `ReferenceError: ctors is not defined`
- `super() call outside a class constructor`, `class newTarget continuation required`
- `internal: function expression not collected in pass 1`
- `lowered bytecode failed verification: use of undefined register 178`
- `Error: JX host stub called before the harness defined it`

None involves the call wire, none traps in Metal, and the decline that precedes
each one is a legacy-SSA or semantic-continuation refusal — not a helper-arity
refusal. The overall pass rate **rose** (1047 → 1070+) on the same binary, which
is other agents' work landing, not this round's.

## 10. Not done

- **C1** — the shim still declines every call. §8 explains why it must land
  before the producer cap moves.
- **Producer cap** (`llvm_entry.rs:5050`, read-only) — the reason the corpus
  delta is 0.
- **Cranelift parity** (`cranelift/builder.rs:2290`, read-only) — still refuses
  the variadic encoding.
- **Host-side `execute_runtime_helper(CallFunction, …)`** — no test calls it
  today, but the new header means a host caller must now construct the 4-slot
  header and tail buffer rather than passing arguments inline. Documented here
  rather than changed, since `call_runtime_helper` (:1086) is shared with the
  fixed-slot families.