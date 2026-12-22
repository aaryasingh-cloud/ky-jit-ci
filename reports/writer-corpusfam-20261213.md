# STATUS — Metal coverage: the own-data interval family (LANDED)

**Date:** 2026-12-12 · **Round:** writer-corpusfam · **Files:** `src/bin/jx/llvm_entry.rs`,
`tests/metal_bench.rs` (only)
**Verdict:** the largest soundly-admissible decline family is admitted; the corpus moves
49 → 55 of 60 with 0 reverse flips and 0 mismatches vs node; every remaining decline is
fail-closed and named; kernels exact; gate VERDICT OK.

---

## 1. The measurement (60-shape corpus, `--tier=metal-only`)

Corpus: `/tmp/opencode/metal-facts-admit/corpus` — 60 programs in six families
(A own-data read, B own-data write, C array read, D array write, E counted loop,
F mixed). Binary: private build `/tmp/opencode/writer-corpusfam/target/debug/jx`
(`md5 7d96d5a4a0738ae9118e29c938ef42f6`), measured with `JX_TRACE_TIER=1` and the
`llvm21-metal` backend line as the admission witness.

**Before this round: 49 admitted / 11 declined.** Decline histogram:

| declines | reason (normalized) | shapes |
|---|---|---|
| 6 | `operand without integer interval CheckedI32Add/CheckedI32Mul iv=Float/Float` | a03, b03, b09, f04, f06, f10 |
| 2 | `store is not a fixed own-data slot` | a07, a10 |
| 1 | `missing definition` | a08 |
| 1 | `own-property store through a child handle` | b06 |
| 1 | `i32 overflow not proven absent I32Add` | f03 |

The largest family is the first: **integer arithmetic over own-data field reads**, where
the interval analysis had no arm for `Op::Load`, so a field read was `Iv::Float` no
matter what the function's own stores proved about the slot.

## 2. The family, and why it is soundly admissible

The object-shaped twin of the buffer element model (`elem_model_maps`), built over
exactly the proofs the T2 own-data admission already makes:

* the handle names a **private** object (`private_objects`) — nothing outside the
  function can have stored into the slot, so every store to it is this function's own
  `Op::Store`, already collected in `obj_stores`;
* the load is admitted only for a **fixed own-data slot** whose must-initialization
  proof holds — the slot was written on every path to the read, so the loaded value is
  one of the stored values;
* the table entry is the **join of the intervals of every stored value**, read off the
  bridge's own sound interval analysis. A join over all stores (including later ones and
  ones in unreachable blocks) is a superset of the value at the load — the
  over-approximation is the only direction the consumers use.

Three deliberate restrictions, each of which only removes coverage:

1. **Keyed by `(shape, slot)`.** Two objects of one shape have the same field types by
   construction, so joining across every object of the shape is a superset of the one
   object this load reads — and it is what lets a *child* handle (named by a
   reference-field load whose defining site is not the child's allocation) key the same
   table the child's own initialising stores wrote, with no def-use walk.
2. **Only proven-`i32` slots.** An entry is published only when `field_kind` pins the
   slot `Scalar { I64, prov: true }` — the one representation an integer operation may
   read. A double field, a reference field, a wider `i64` and an untypable field keep
   no entry, so a load of one stays `Float` exactly as before.
3. **Fail-closed per slot.** The fixpoint is a growth, so a slot still moving when the
   budget (`OBJ_BUDGET = 8`) stops is *below* its least fixpoint — the unsound
   direction. A moving slot is failed closed to `Rng::TOP` when every folded value was
   an integer (the field's static type proves the word is an `i32`) and to `Float` when
   one was not. A settled slot keeps its fixpoint.

The table is read at exactly one place — `op_range`'s `Op::Load` arm — and it is
*additional evidence* at the interval gate: a proven range discharges the no-overflow
proof, an unproven one keeps the decline (or the guarded path). No existing check is
weakened, and no value is ever computed from an interval.

## 3. Corpus delta (measured, both directions)

| | before | after |
|---|---|---|
| admitted | 49 | **55** |
| declined | 11 | **5** |
| reverse flips (admit → decline) | — | **0** |
| mismatches vs node (admitted files) | — | **0** |

New admissions, all six of the target family: `a03`, `b03`, `b09`, `f04`, `f06`, `f10`.
`f03`'s refusal *moved* — from `i32 overflow not proven absent` to `unsupported
parameter type` — because the loop bound read off a field is now proven, which retires
the overflow gate and leaves the next real one (the buffer-length witness, derived in
the speculation pass that is given no object context). Two further shapes outside the
corpus (`function f(){ var o = {x: 41}; … s = s + o.x; … }`) are admitted too, with the
exact answer on every path.

The five remaining declines, each fail-closed and named:

| shape | gate |
|---|---|
| a07, a10 | `store is not a fixed own-data slot` (a bool field has no machine representation yet) |
| a08 | `missing definition` (a string field) |
| b06 | `own-property store through a child handle` |
| f03 | `unsupported parameter type` (the buffer-length witness) |

## 4. Adversarial

| shape | outcome |
|---|---|
| a non-private object (handle reaches a call) | declines `store into a non-buffer object` — no table entry exists |
| `p.x + q.x` with both fields `2000000000` | the model proves the sum overflows i32; the overflow gate refuses, the aligned receiver declines (the guard's exit carries a non-integer live value), the unit keeps its strict decline — **never the wrapped `-294967296`**; the VM answers `4000000000` |
| `o.a = o.a + o.a` in a loop (self-referential slot) | the first round folds a `Float`, the slot fails closed, the unit declines `operand without integer interval`; the VM answers `64` |
| the cross-object join (`p.x` carrying `[1, 1000000]` for a field `p` wrote `1` into) | the answer is still exact — the interval licenses a proof, never a value |
| a bool / string / mixed field | declines by name (gates above) |

## 5. Gates

| gate | result |
|---|---|
| kernels (private build, default tier) | `fib=832040`, `mandelbrot=97350000`, `spectral=0`, `fannkuch=-29539`, `nbody=-5902` — **all exact** |
| `cargo test --test metal_bench` | see §6 |
| `cargo test --bin jx` (llvm_entry's own unit tests) | see §6 |
| 60-shape corpus vs node | 55 admitted, 0 mismatches; the 5 declines are exit-1 with empty stdout (metal-only semantics) |
| kernel compile time | fib 0.05 s, spectral 0.09 s, mandelbrot 1.23 s — the no-store early-out means a program with no own-data stores pays exactly what it paid before |

## 6. Tests

`tests/metal_bench.rs::own_data_interval_family` — 9 new tests: the family admitted
(6 shapes, each differentially against vm-only, reference-only and node), the
loop-bound-read-off-a-field refusal moving to the next named gate, the cross-object
join never changing an answer, a proven overflow never answering a wrapped word, a
non-private object still declining, a field the registry cannot type still declining
(bool / mixed / string), a store through a child handle still declining, a
never-settling field accumulator failing closed, and no reverse flips across the
previously admitted families.

One pre-existing pinned test moved with the change and was updated honestly rather than
weakened: `realm_stable_shape_identity::the_declined_shape_bearing_programs_still_decline_with_the_same_gate`
pinned three shape-bearing declines; two of them are admitted now (the family above), so
the test keeps the one that still declines — the non-private handle, by name — and the
two admissions are pinned beside it in
`the_newly_admitted_shape_bearing_programs_answer_exactly`.

## 7. What this does not change

* With no own-data stores the model is empty and no round of the interval analysis is
  spent deriving it (early-out) — every kernel takes that path.
* The bytecode route (`JX_METAL_BYTECODE`) is untouched and still default-off; the
  route on/off corpus delta is unchanged in both directions.
* No verification is weakened: the model is additional evidence at one gate, and every
  consumer of an interval consumes it only to refuse.