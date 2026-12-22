# Round 69 — a boxed branch condition needs a `ToBoolean` wire row that does not exist

Date: 2026-12-03
Owner: agent 3 (Metal / native path)
Files touched: `tests/metal_bench.rs` only (4 new tests, ~275 lines). No `src/` change.

## 1. What was asked

Admit bytecode-path `while`/`if` programs whose condition is a **boxed (ptr)**
value: in `llvm_entry`, rewrite a boxed `Jcc`/guard condition into a
`ToBoolean` runtime-helper call yielding an integer word, then branch on that
word.

## 2. What landed: nothing in `src/`, and that is the correct outcome

The change cannot be implemented from the files I own. The exact blocker is a
missing row, and it is missing in a file I am forbidden to edit.

### 2.1 `RuntimeHelper::ToBoolean` has no pinned wire row

`src/backend/metal_dispatch.rs` carries the helper in three places, but only
two of the three matter to the emitter:

| Where | What | Line |
|-------|------|------|
| `RuntimeHelper` enum | variant `ToBoolean` | `:425` |
| `RUNTIME_HELPER_ALL` | first entry | `:641` |
| `RUNTIME_HELPER_TABLE` | entry, symbol `jx_rt_to_boolean`, `fixed_args: 1`, `variadic: false`, `effects: PURE` | `:588` |
| **`helper_arg_kinds`** | **falls through to `_ => return None`** | `:752-793` |
| **`helper_wire_arity`** | **falls through to `_ => return None`** | `:833-851` |

Only ten families are pinned — `AllocObject`, `PinRoot`, `SameRootObject`,
`ReadRootSlot`, `StoreRootScalar`, `StoreRootReference`, `LoadRootReference`,
`ReleaseRoot`, `RootShape`, `CallFunction` — and the comment at `:847-849`
states the policy outright: *"Every other helper is unspecified until its shim
exists."*

### 2.2 An emitted `ToBoolean` call is therefore a guaranteed decline

`src/backend/llvm/builder.rs::lower_helper_call` (`:1260`) resolves the wire
encoding before it builds anything, and hard-errors on `None`:

```
let (fixed, variadic) = helper_wire_arity(id).ok_or_else(|| format!(
    "runtime helper {symbol}: no native wire encoding is specified for its \
     arguments; falling back to JX-VM bytecode"))?;
let kinds = helper_arg_kinds(id).ok_or_else(|| /* same */)?;
```

(`:1288-1299`.) So emitting a `ToBoolean` `HelperCall` from the bridge does not
admit the shape — it converts a *structural* decline into a *helper-resolution*
decline, one stage later, with a worse diagnostic. Pinning the row is a
`src/backend/**` change, which is out of scope for this task.

Pinning it is also not something the bridge could do unilaterally even if the
file were writable: `HelperArgKind::Tagged` derives its tag from the argument's
machine type via `wire_tag_for_mty`, which is sound only because exactly one
tagged slot exists per pinned family. A truthiness helper takes a value of
*any* representation, so its single slot is not one tag — the row needs a
decision about how a tagged word of unknown representation is described, and
that decision belongs to the backend owner.

### 2.3 `llvm_entry.rs` is not on the bytecode path at all

The task names `llvm_entry` as the place to make the rewrite. It is the
**AST→SSA** bridge: it contains no reference to
`lower::bytecode_to_pcssa::build_view` (its only `BytecodeModule` /
`BytecodeFunction` / `Constant` / `Marker` / `Pc` uses are inside its
`#[cfg(test)]` module at `:7330`). The bytecode-path decline lives in
`builder.rs::lower_cond_to_bool` (`:1757-1801`) — also a forbidden file — and
bytecode-path native execution does not even build PC-SSA: it goes through
`MetalV2ScalarRegion::compile` (`native_v2.rs:216`), a narrow straight-line
scalar slice.

### 2.4 The AST path already fail-closes on the adversarial case

`lower/ast_to_ssa.rs::truthy_of_repr` (`:22652`) is the existing sound
implementation, and it *rejects* `Repr::Unknown` rather than guessing. Its
comment records exactly the failure a raw tag read would produce: a double's
IEEE-754 bits are non-zero for every value but `0.0`, so NaN reads truthy; a
string's pointer is non-null even for `""`; and `undefined`'s sentinel is the
integer 1, so it reads truthy. Every op it does emit (`I32Ne`, `I32Mul`,
`F64Eq`) is typed `MType::I8`, so the bridge's own non-`I8` branch decline is
defensive and unreachable from that path.

The adversarial requirement in the task — a condition with a potential side
effect must go through the helper, never a raw tag read — is therefore already
satisfied, in the lowerer, fail-closed.

## 3. What landed instead: the boundary, pinned

Four tests in `tests/metal_bench.rs`, new module `boxed_branch_conditions`
(`#[cfg(feature = "llvm-backend")]`):

| Test | Pins |
|------|------|
| `every_boxed_condition_shape_answers_the_same_on_every_path` | 10 shapes × `if`: object, non-empty/empty string, `0`/`-0`/`NaN`/`1`, `undefined`, `null`, boolean. Each must answer the node-pinned value on `vm-only` **and** `reference-only`; `metal-only` must either answer the same number or decline cleanly (exit 1, named gate, no stdout). |
| `a_while_loop_over_a_boxed_condition_counts_the_same_on_every_path` | 3 loop shapes where the loop exits *because* the condition went falsy — string shrinks to `""`, number counts to `0`, boolean flag cleared. The iteration count is the observable, so a wrong truthiness shows up as a hang or an off-by-one. |
| `a_side_effecting_condition_is_never_answered_by_a_raw_tag_read` | The adversarial half: a function returning `""`, a getter returning `undefined`, and a `while` whose condition is a call. Each pins the falsy arm **and** the side-effect count (exactly once / exactly three). A native path that re-read, speculated past, or tag-tested the condition fails. |
| `an_unknown_representation_condition_declines_naming_truthiness` | The boundary itself: the decline must name truthiness and print nothing, while both generic paths still answer `0\n0\n`. If the refusal ever disappears without the wire row being pinned, this fails. |

The four shapes a raw zero-test answers wrong are called out in a table in the
module doc comment, so the reason the helper is required is recorded next to
the tests that enforce it.

## 4. Measurements

### 4.1 Corpus — the delta is exactly 0

`--tier=metal-only`, from the ir root, 223 files, same taxonomy as rounds
65-68 (`completed | legacy-ssa-gate | cap-blocked | other-decline`):

| Corpus | completed | legacy-ssa-gate | cap-blocked | other-decline |
|--------|-----------|-----------------|-------------|---------------|
| 223-file, before | 10 | 82 | 0 | 131 |
| 223-file, after  | 10 | 82 | 0 | 131 |

Per-file diff is empty in both directions. The 60-shape corpus no longer exists
on disk (round 67), so only the 223-file corpus was re-measured.

Grouping every decline reason confirms *why* the delta is 0 — **no corpus file
is blocked by a boxed branch condition**:

```
71 native IR contains a semantic operation without a checked continuation
51 legacy native lowering declined before entry: fallback: indirect call on a
   value whose type is not statically known
10 COMPLETED
 7 Metal scalar bridge: only a packed-double buffer is admitted AllocArray
 5 legacy native lowering declined before entry: fallback: `try`/`throw
 5 Metal scalar bridge: global variable area not admitted
 4 Metal scalar bridge: unsupported SSA operation Print
 4 Metal scalar bridge: unsupported SSA operation ConstString "5"
 …
```

The nearest neighbour is the legacy gate's *"truthiness of a value whose type is
not statically known"*, which fires on a different shape (a parameter whose
representation the call sites never agree on) and is a lowerer refusal, not a
bridge one.

### 4.2 Verification

| Check | Result |
|-------|--------|
| `cargo build --bin jx` | clean (1 pre-existing dead-code warning, `build_fact_index`, test-only) |
| `cargo test --test metal_bench` | 25 passed, 0 failed, 1 ignored (21 pre-existing + 4 new) |
| `cargo test --lib backend::llvm` | 90 passed, 0 failed |
| `cargo test --lib backend::mssa` | 80 passed, 0 failed |
| `cargo test --lib backend::metal_dispatch` | 40 passed, 0 failed |
| `cargo test --lib backend` (whole) | 375 passed, **15 failed** — all in `backend::x86_64::simd::*` and `backend::x86_64::kernel_spill_counts_are_pinned` |
| 5 kernels vs node v22.23.5 | fib=832040, mandelbrot=97350000, spectral=0, fannkuch=-29539, nbody=-5902 — all MATCH, unchanged |
| `regress_gate.py` | PASS=1092 FAIL=8 (99.27%), newly-failing **0**, kernel mismatches **0**, VERDICT OK |

The 15 `backend::x86_64` failures are another agent's domain: `src/backend/**`
is forbidden to me and I modified nothing there (`src/backend/x86_64.rs` mtime
11-30, untouched). Every backend module I could touch is green.

## 5. What the next lift needs

Pinning `RuntimeHelper::ToBoolean` in `src/backend/metal_dispatch.rs`:

```rust
// helper_arg_kinds
RuntimeHelper::ToBoolean => &[Tagged],   // or whatever the shim's ABI says
// helper_wire_arity
RuntimeHelper::ToBoolean => (1, false),
```

That is a `src/backend/**` change and needs the shim's real ABI — in particular
how a single tagged slot describes a word of unknown representation. Once the
row exists, the rewrite the task describes becomes a small emitter change in
`builder.rs::lower_cond_to_bool` (also `src/backend/**`), not a bridge change.
Until then the honest outcome is the decline that already happens, and the VM
answers.