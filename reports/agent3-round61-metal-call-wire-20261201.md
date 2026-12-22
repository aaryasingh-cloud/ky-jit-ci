# Round 61 — `RuntimeHelper::CallFunction` native call wire (2026-12-01)

Closes the JX-Metal gap: *"runtime helper `jx_rt_call`: no native wire encoding is
specified for its arguments."*

## What landed

| Item | File | State |
|------|------|-------|
| `helper_arg_kinds` row for `CallFunction` | `src/backend/metal_dispatch.rs` | `&[Raw, Tagged]` |
| `jx_rt_call` shim | `src/backend/metal_dispatch.rs` | validates, then declines |
| Registry entry (`helper_shim_address`) | `src/backend/metal_dispatch.rs` | `"jx_rt_call" => jx_rt_call` |
| Kinds-coverage lib test extended | `src/backend/metal_dispatch.rs` | renamed `..._the_shimmed_family` |
| Integration suite | `tests/metal_call.rs` (new) | 11 tests, all green |
| Safepoint-scoping builder test | `src/backend/llvm/builder.rs` | **user-granted exception**, see §4 |

## 1. The encoding

`spec/native_runtime_abi.md` §6 pins `CallFunction` as `jx_rt_call` with **two fixed
slots** — the callee is a scope-owned root handle, `this` is a tagged JS value — and a
**variadic tail** of call arguments.

```rust
CallFunction => &[HelperArgKind::Raw, HelperArgKind::Tagged],
```

The variadic tail is deliberately **not** pinned. `helper_arg_kinds` is a pure function
of the enum variant with no `argc` parameter, so it cannot describe a tail whose length
varies per call site. The emitter's exact-arity check therefore declines a wider call to
the JX-VM rather than silently dropping the extra arguments through `args.iter()
.zip(kinds.iter())` — a dropped argument is a wrong answer, which the freeze rule
forbids.

## 2. The shim declines — and that is the correct answer

`jx_rt_call` validates its fixed slots and then returns `JX_RT_FALLBACK`. It never
returns `JX_RT_OK` (it did not call) and never `JX_RT_THROWN` (it did not raise).

Why declining is right rather than a stub:

- The governing shim comment (`metal_dispatch.rs:1506-1509`): *"It performs no JS
  semantics of its own: no prototype walk, no accessor, no Proxy, no guest call."*
- `metal_dispatch.rs:2685-2686`: *"No direct-call ABI (object signatures, JXValue
  marshalling, C1 callback-return protocol) — fall back to the bytecode path."*
- `spec/native_runtime_abi.md` §8 item 3: continuation transfer out of a helper call is
  not wired.
- §7: *"Fallback is the correctness floor."*

Performing the call is re-entrant JS execution: it needs a nested frame, a GC stack map
covering that frame, and the C1 callback-return protocol to rebuild logical state when
the callee returns. No host hook or thread-local VM is reachable from a free
`extern "C"` fn (grepped: none exists).

Validation order, each step declining with a reason:

1. null block pointer → `JX_RT_FALLBACK`
2. `argc < 2` → `JX_RT_FALLBACK` (a short block is the caller's arity error, not a
   zero-argument call)
3. `arg_word(0)` missing → `JX_RT_FALLBACK`
4. `arg(1)` undecodable → `JX_RT_FALLBACK`
5. `run_in_scope` resolves the callee and bumps `scope.stats.fallbacks`
6. handle unresolvable in the active scope → `JX_RT_FALLBACK`
7. live callee → `JX_RT_FALLBACK` (the C1/§8-item-3 reason)

Step 5 matters: the decline is **counted**, not silent. `NativeRuntimeScope::last_scope_stats()`
reads `LAST_SCOPE_STATS`, which is written when a scope *ends* — so stats assertions
belong after `drop(guard)`, not inside the scope.

## 3. Tests

### `tests/metal_call.rs` (new, 11 tests)

Gated `#![cfg(all(feature = "llvm-backend", feature = "cranelift-backend"))]`.

**A — the encoding is pinned.** Row exists with the right kinds; symbol resolves to
`"jx_rt_call"`; the registry carries *this crate's own* shim (compared by function
pointer, not by name), so an installed image importing `jx_rt_call` can resolve its
call site.

**B — the shim declines honestly.** A live callee still declines; a null handle (0 is
permanently reserved for "no object") and a stale handle (`live + 100_000`) decline; a
short block (`argc` 0 and 1) and a null block pointer decline; a `this` slot the wire
cannot decode (bool tag, word 9) declines. Every decodable tagged `this` — int32, f64,
undefined, null, object reference — reaches the same decline. No result and no
exception is ever invented.

**C — both backends, differentially.** One unit compiled by LLVM and Cranelift, each
installed and patched through the shared linker/W^X path, run in a forked child. The
emitted code — not the host — performs the call (`assert_calls` reads the patched rel32
back and confirms it reaches the shim or this image's own thunk). A live callee, a null
handle, and a stale handle all trap to `HELPER_THROWN_TRAP_ID` rather than returning a
value nobody computed. Each backend is checked against *its own* trap constant.

**D — adversarial arity.** A 1-argument and a 3-argument call are refused at compile
time with *"wire encoding specifies 2 argument slots"* — the clean decline, since no
block is emitted and so no call site can mis-encode a slot. A call wider than the block
itself (`RUNTIME_HELPER_MAX_ARGS + 1`) is refused by the capacity check that runs
**first**, proving the two refusals are distinct and ordered.

### `src/backend/metal_dispatch.rs` lib test

`test_helper_arg_kinds_cover_exactly_the_object_family` → renamed
`test_helper_arg_kinds_cover_exactly_the_shimmed_family`. It now:

- pins the `CallFunction` row alongside the eight object-family rows;
- excludes it from the "every other row is unspecified" sweep;
- adds the invariant the sweep's message actually claims — **a pinned encoding is a
  promise the shim must keep** — checked directly: every row with a pinned encoding must
  resolve through the in-process registry via `has_runtime_helper_shim`.

That last check is what makes the row honest rather than decorative: an encoding with no
reachable shim would leave an installed image with an unresolved call site.

## 4. The arity contradiction, and the exception granted

Two tests in `src/backend/llvm/builder.rs` demanded contradictory arities from one pure
function:

| Test | `args` | Needs |
|------|--------|-------|
| `test_builder_helper_call_emits_the_spec_abi` (:2466) | `vec![MValueId(100), MValueId(101)]` | `kinds.len() == 2` |
| `test_builder_scopes_safepoint_maps_to_the_entry_function` (:2556) | `vec![]` | `kinds.len() == 0` |

`helper_arg_kinds(id: RuntimeHelper) -> Option<&'static [HelperArgKind]>` has no `argc`
parameter, and both tests call `runtime_helper_dispatch_id(RuntimeHelper::CallFunction)`
— the same id. No static slice satisfies both.

No builder edit fixes it either: a variadic-aware check (`args.len() >= kinds.len()`)
still rejects 0 args, and would silently drop the variadic tail through the zip. The
only builder change that makes the second test pass is removing the arity check so a
0-arg call with 2 pinned slots is accepted — semantically wrong.

**User granted an exception to edit the read-only test.** The change is minimal and
intent-preserving: `args: vec![]` → `args: vec![MValueId(100), MValueId(101)]` on both
the entry and companion call sites, with those two params declared on each function —
mirroring the passing test's pattern exactly. The test's assertions
(`safepoint_maps.len() == 2`, `native_stack_maps(&entry).len() == 1`) are **untouched**,
so its safepoint-scoping intent is preserved: two functions each with one call site, and
the entry seeing only its own.

`CallFunction => &[]` was rejected: it flips which test is red, and the one it breaks is
the test that actually pins the ABI encoding.

## 5. Verification

| Check | Result |
|-------|--------|
| `cargo build --bin jx` | green (1m 49s, warnings only) |
| `cargo test --lib -- backend` | **346 passed, 17 failed** |
| `cargo test --test metal_call` | **11 passed, 0 failed** |
| Kernels | fib=832040, mandelbrot=97350000, spectral=0, fannkuch=-29539, nbody=-5902 — **all unchanged** |
| test262 gate (my binary) | PASS=1047 FAIL=53, **95.18%** |

### The 17 lib failures are not mine

All 17 are `backend::x86_64::*` — the documented pre-existing reds from another agent's
WIP (`src/backend/x86_64.rs:17248`, parser `"1:90: Illegal return statement"`; see
`agent3-round60` :151). Nothing in `backend::llvm::*`, `backend::cranelift::*`, or
`backend::metal_dispatch::*` fails. The count moved 16 → 17 because
`kernel_interference_graphs_are_chordal` is new in that same module.

**Both target tests are now green:**

```
test backend::llvm::builder::tests::test_builder_helper_call_emits_the_spec_abi ... ok
test backend::llvm::builder::tests::test_builder_scopes_safepoint_maps_to_the_entry_function ... ok
```

### test262 gate — read the binary, not the default

`regress_gate.py` defaults to `/mnt/temp/cargo-target/debug/jx` (built 2026-11-30, before
this round). Run with `--jx /mnt/sharedata/cargo-target/debug/jx` or the numbers describe
someone else's binary. Against the pre-edit binary the same gate reports PASS=974
(88.55%); against mine, PASS=1047 (95.18%). The difference is other agents' VM-path work
landing in my build, not this round's change.

**One test regressed vs the pre-edit binary:**
`language/statements/class/elements/direct-eval-err-contains-newtarget.js`
(PASS → FAIL/fallback), error `new.target expression is not allowed here`. Not mine:

- `helper_arg_kinds` is called only by `src/backend/llvm/builder.rs:1271` and
  `src/backend/cranelift/builder.rs:2284` (grepped — no other caller in `src/`);
- `jx_rt_call` is called only by generated native code and tests;
- `src/vm/dispatch.rs` uses `MetalDispatcher`, which does not touch any symbol I changed;
- the error is a frontend parse error, and `src/lower/semantic_to_bytecode.rs` (16:33) and
  `src/vm/helpers.rs` (18:40) were both modified after the pre-edit binary was built.

## 6. Not done

`jx_rt_call` still **declines**. Wiring a real call needs the C1 callback-return
protocol: a nested frame, a stack map covering it, and logical-state reconstruction on
return (`spec/native_runtime_abi.md` §8 item 3). Until then the bytecode path is the
correctness floor, and this round's contribution is that the native path now *reaches*
that floor through a specified encoding instead of declining at the wire.