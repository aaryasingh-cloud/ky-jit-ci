# spectral Metal decline — root cause (off-limits file, needs `src/bin/jx/llvm_entry.rs` owner)

**Date**: 2026-12-01
**Reporter**: VM/lowering agent
**Status**: root-caused to a minimal reproducer; **not fixable in `src/lower/**` or `src/vm/**`** — the defect is in the
interval solver. Hand-off document for the owner of `src/bin/jx/llvm_entry.rs`.

---

## 1. Symptom

```
$ jx --tier=metal-only bench/jx/spectral.js
jx: Metal scalar bridge: interval analysis did not converge
```

1.80 s wall (vs 0.04 s for `fib`, which admits) — the 1,000,000-visit budget at
`src/bin/jx/llvm_entry.rs:637` (`IV_BUDGET`) is genuinely exhausted, not hit early.

The other four kernels are unaffected: `fib` and `mandelbrot` admit
(`JX-TIER: compiled`, exact checksums); `fannkuch` and `nbody` decline at
compile time with precise, correct refusals raised from `src/lower/ast_to_ssa.rs`
(see §5).

## 2. Minimal reproducer (12 lines, deterministic)

`/tmp/opencode/vm-fix3/sp_f.js`:

```js
let N = 50;
let iters = 100;
let it = 0;
while (it < iters) {
  let i = 0;
  while (i < N) { i = i + 1; }
  it = it + 1;
}
let total = 0;
let t = 0;
while (t < N) { total = total + 1; t = t + 1; }
print(total);          // node v22.23.5 → 50; jx default tier → 50 (agree)
```

`--tier=metal-only` → `interval analysis did not converge`, reproducibly (3/3 runs).

The correct abstract state is trivial and small: `it ∈ [0,100]`, `i ∈ [0,50]`,
`t ∈ [0,50]`, `total ∈ [0,50]`. Any monotone interval fixpoint settles this in a
few hundred visits.

## 3. Bisection results (all `--tier=metal-only`)

| Variant | Change from reproducer | Result |
|---------|------------------------|--------|
| `sp_min.js` | drop the trailing `total` loop | **compiles** |
| `sp_c.js` | trailing loop, dead `t`, no accumulator | **compiles** |
| `sp_e.js` | trailing loop, `total = total + t` (`t` live) | **compiles** |
| `sp14.js` | inner loop's `i` made live (`let z = i;`) | **compiles** |
| `sp_g.js` | trailing loop statements reordered | **fails** |
| `sp_h.js` | trailing loop alone, no nested loops | **compiles** |
| `sp9.js` | three nested loops, no arrays | **compiles** |
| `sp1/sp2/sp4/sp5/sp8` | spectral variants | decline earlier, at `array allocation is not a private stack buffer` (unrelated, known bridge limit) |

**Trip-count sweep on the reproducer** (`N` varied independently):

| `iters` | 1 | 2 | 3 | 4 | 5 | 100 |
|---|---|---|---|---|---|---|
| result | compiles | compiles | compiles | **fails** | **fails** | **fails** |

Identical for every `N` tested (2, 5, 10, 20, 30, 40, 50). The boundary is
**exactly `iters = 4`**, independent of the inner loop's bound.

**The boundary tracks the *number of distinct values* of the outer counter, not
its magnitude.** Re-running with `it = it + 2`, `it = it + 3` and `it = it + 10`:

| step | compiles (distinct `it` values) | fails (distinct `it` values) |
|---|---|---|
| `+1` | `iters ≤ 3` → 4 values | `iters ≥ 4` → 5 values |
| `+2` | `iters ≤ 6` → 4 values | `iters ≥ 7` → 5 values |
| `+3` | `iters ≤ 9` → 4 values | `iters ≥ 10` → 5 values |
| `+10` | `iters ≤ 30` → 4 values | `iters ≥ 39` → 5 values |

So the rule is exact and step-invariant: **4 distinct values of the outer counter
converge, 5 do not.** Five creep rounds on an eight-block program cannot plausibly
cost 1,000,000 visits, so this is genuine **non-termination (oscillation)**, not
slowness. It is also not a magnitude effect — `iters = 100` with step `+1` and
`iters = 39` with step `+10` fail identically while taking the same number of
distinct values.

## 4. Root cause

### 4.1 The boundary is 4 distinct values of the outer counter

`src/bin/jx/llvm_entry.rs:560` — `const WIDEN_AFTER: u32 = 3;`

The growth counter at `:1163-1169` fires `widen_moved` on the **4th** countable
change of a slot (`growth >= 3` is tested before the increment, and `Iv::Bot`
never counts as a growth). Four distinct values of `it` produce exactly three
countable changes, and five produce four — which is the measured boundary, across
four different step sizes (§3).

I could not confirm from the outside *which* pass exhausts the budget, because
both passes return the same string (§4.4) and `analyze` (`:862-873`) runs the
widening pass only when the exact pass has already failed. The `WIDEN_AFTER`
correlation is therefore a strong hypothesis rather than a proven mechanism; the
owner can settle it in one run by making the two messages differ.

### 4.2 `widen_moved` is not monotone — it can *shrink* a bound

`src/bin/jx/llvm_entry.rs:614-620`:

```rust
fn widen_moved(old: Iv, new: Iv) -> Iv {
    let (Iv::Rng(o), Iv::Rng(n)) = (old, new) else { return new };
    let lo = if n.lo < o.lo { thresh_below(n.lo) } else { n.lo };
    let hi = if n.hi > o.hi { thresh_above(n.hi) } else { n.hi };
    Iv::Rng(Rng { lo, hi }.clamp())
}
```

The bound that did **not** move outward is taken from `new`, not from `old`. So
whenever `new` is narrower than `old` on one side, the result is narrower than
`old` on that side:

* `old = [0,100]`, `new = [-5,50]` → `lo = thresh_below(-5) = -8`,
  `hi = 50` (because `50 > 100` is false) → **`[-8,50]`**: the high bound shrank
  from 100 to 50.
* `old = [0,100]`, `new = [5,200]` → `lo = 5` (because `5 < 0` is false) → **`[5,256]`**:
  the low bound shrank from 0 to 5.

The doc comment directly above (`:608-613`) states the intent — "Widening a bound
that did not move would discard information the analysis already has" — and the
code then does exactly that for the *other* bound. A widening operator that can
shrink is not a widening operator.

### 4.3 `solve`'s in-state update has no monotonicity guard

`src/bin/jx/llvm_entry.rs:1172-1175`:

```rust
if acc != in_state[dst] {
    in_state[dst] = acc;
    queue.push_back(dst);
}
```

`acc` is recomputed from scratch on every visit and **replaces** the stored state
rather than being joined with it. Combined with §4.2 (and with the
predecessor-filtering join at `:1126-1147`, which computes `acc` over a *subset*
of `preds[dst]`), a visit can store a strictly narrower state than the one
already there. The next visit recomputes the wider join, stores it, and the slot
oscillates: widen → shrink → widen → shrink …, re-queued every time, until
`IV_BUDGET` is exhausted.

This is why the failure is sensitive to *liveness* rather than to program
semantics (§3): whether a predecessor is dropped from the filtered join depends
on incidental SSA shape, not on anything the program computes.

### 4.4 The error message cannot say which pass failed

`src/bin/jx/llvm_entry.rs:862-873`:

```rust
if let Ok(s) = solve(f, edges, bufs, false, seed, prog, memo) {
    return Ok(s);
}
let w = solve(f, edges, bufs, true, seed, prog, memo)?;
Ok(w)
```

Both passes return the *same* string from `:1076`. Pass 2 runs only when pass 1
fails, so the message is emitted by whichever pass exhausted the budget, and
nothing in the output distinguishes them. That is the main reason this took a
bisection to localise rather than a single read.

## 5. Recommended fixes (owner's call — I did not edit this file)

1. **Make `widen_moved` monotone** (`:614-620`). Keep the old bound when the new
   one did not move outward:
   ```rust
   let lo = if n.lo < o.lo { thresh_below(n.lo) } else { o.lo };
   let hi = if n.hi > o.hi { thresh_above(n.hi) } else { o.hi };
   ```
   This is the minimal change and directly removes the shrink.
2. **Make the in-state update monotone** (`:1172-1175`) as a defence in depth:
   ```rust
   let merged: Vec<Iv> = (0..np).map(|k| iv_join(in_state[dst][k], acc[k])).collect();
   if merged != in_state[dst] { in_state[dst] = merged; queue.push_back(dst); }
   ```
   This guarantees termination regardless of what any individual transfer does.
   Note it weakens the `phi_cond` refinement (`:1100-1147`) for values that were
   already wider — acceptable, because the analysis only ever needs an
   over-approximation in order to *refuse* a proof, never an exact one.
3. **Distinguish the passes in the error** (`:1076`), e.g.
   `"interval analysis did not converge (exact pass)"` vs
   `"(widening pass)"`, so the next occurrence is localisable from the message.

## 6. Why this is not fixable from `src/lower/**` or `src/vm/**`

* The reproducer's lowering is a *correct* SSA for the program; the abstract
  state is trivially finite. The VM and the reference interpreter both compute
  the right answer (node and `jx` agree: `50`), so there is no semantic defect to
  fix on my side.
* Convergence currently depends on incidental liveness (§3): making `i` or `t`
  live makes the same program compile. Changing the lowering to dodge that would
  be a workaround for a solver defect, would not generalise (any dead loop
  counter can reappear), and would put the four kernels that currently admit
  (`fib`, `mandelbrot`, plus the probe programs of §3) at risk.
* The 5 kernel checksums are unaffected either way — `spectral` declines, so the
  default (hybrid) tier still runs it on the generic path and still prints `0`.

## 7. State of the other two kernels (this agent's files, both landed)

Both decline **at compile time** with precise, sound refusals raised from
`src/lower/ast_to_ssa.rs`; neither reaches the bridge:

```
$ jx --tier=metal-only bench/jx/fannkuch.js
fallback: a computed array index is not proven integral and in i32 range at
compile time: arrays have no property slots, so a fractional or out-of-range
index cannot be stored as an element

$ jx --tier=metal-only bench/jx/nbody.js
fallback: `ToInt32` of a double value not proven to lie in [-2^31, 2^31):
`F64ToI32` saturates outside that interval while `ToInt32` wraps modulo 2^32,
so the conversion is not expressible in this SSA
```

Admission is impossible for both, established empirically: the bridge admits only
`ElemKind::PackedDouble` **private stack buffers allocated in the entry block**
with a compile-time-constant length. `fannkuch`'s `count`/`perm` are top-level
globals and `p` is allocated inside `if (p0 > 0)` within the
`while (permcount <= 40320)` body; `nbody`'s `px`…`mass` are top-level globals.
Both refusals are therefore correct and are the most precise reason available.