# Trip-count / integer-range analysis for the Metal scalar bridge

**Date**: 2026-11-30
**Agent**: 3 (mandelbrot Metal admission)
**Owned files touched**: `src/opt/tripcount.rs` (new), `src/opt/mod.rs` (one line: `pub mod tripcount;`), `tests/verify/tripcount.rs` (new), `tests/verify/main.rs` (one `mod` line), `tests/metal_bench.rs` (one new test)

---

## 1. The diagnosed decline

```
$ jx --tier=metal-only bench/jx/mandelbrot.js
jx: Metal scalar bridge: i32 overflow not proven absent
   CheckedI32Add { left: VReg(15), right: VReg(1), trap: TrapId(1) }
   ra=Rng { lo: 0, hi: 2147483647 } rb=Rng { lo: 0, hi: 1000 }
```

The site is `checksum = checksum + k` at the i-loop latch (block B14, op[0]) of
`fn <main>`. `rb` is already tight — the existing interval analysis proves
`k ∈ [0, 1000]` from the k-loop guard. `ra` is `Top` because `checksum` is a
**loop-carried accumulator**: its range is the *product* of three enclosing
trip counts (6000 × 8 × 8 = 384 000 executions of `+ k`), which no per-block
interval fixpoint can derive. Raising `IV_BUDGET` to 8 M does not converge
(7.25 s) — the value genuinely grows without a per-iteration bound.

The check itself is at `src/bin/jx/llvm_entry.rs:3287`, with the predicate at
`:260`: `add_overflows(a, b) = a.lo + b.lo < IMIN || a.hi + b.hi > IMAX`.

## 2. What was built

`src/opt/tripcount.rs` (~1 710 lines) — a trip-count and integer-range analysis
over the **Braun SSA** (`crate::ssa::braun`), the exact IR `llvm_entry` matches
on. Pipeline:

1. **Plain interval fixpoint** — conservative from-below transfer; every
   unmodelled op yields `Top`/non-integer, so it is sound by construction.
   Growth-based inline widening (`WIDEN_AFTER = 4`) only for header slots the
   back edge actually *rewrites* (`back_edge_rewrites`), so constants settle and
   are never widened, while accumulators are.
2. **Loop discovery** — dominators + back edges (latch-side args), natural-loop
   bodies, `fwd` slot maps.
3. **IV recognition** — `init`/`step`/`bound`/`inclusive` from the guard, with a
   replayable `IvEvidence` and a derived trip count.
4. **Accumulator closure** — for a carried slot `x` updated by `+delta` at most
   once per innermost-loop body execution, entering with `E`, under enclosing
   trips `T1..Tn`: `x ∈ [E.lo + (ΠT)·D.lo, E.hi + (ΠT)·D.hi]`. The bound is
   pinned at **every** header slot the outward walk crosses (pinning only the
   outermost lets inner slots widen back to `Top` and erases the bound).
5. **Re-run from the bottom** between phases — widening is irreversible, so a
   slot widened before its bound was known can never recover.

Every published bound carries a `TripCountWitness` (`entry`, `increment`,
`nest`, per-loop `IvEvidence`) that replays on its own via
`recompute_executions` / `recompute_bound` / `recompute_trips`.

For mandelbrot: `checksum ∈ [0, 384 000 000]`, so `checksum + k` has
`hi = 384 001 000 < IMAX` — provably overflow-free.

## 3. A real soundness bug the independent checker caught

`tests/verify/tripcount.rs` was written as an independent checker that
re-derives every number from the witness alone. Its adversarial case — an
accumulator that genuinely reaches 10^13 — **failed**: the add was admitted.

Root cause: the overflow predicates were written over the *saturating* helpers,
`sat_add(a,b) = (a+b).clamp(IMIN, IMAX)`. A saturating sum lands exactly on
`IMAX`, so `sat_add(IMAX, 1000) > IMAX` could never fire — the predicate was
structurally incapable of reporting an overflow at the top of the range.
`sub_overflows` and `mul_overflows` had the same defect.

Fixed by computing the three predicates in `i128` without clamping
(`src/opt/tripcount.rs:154-183`), with a regression test
(`the_overflow_predicate_is_not_defeated_by_saturation`). The hull
*constructors* (`add`/`sub`/`mul`) still clamp, which is correct: a value above
`IMAX` is not an i32, and the predicate reads the pre-add hulls.

This is exactly finding F3 in practice: a fact that looks valid and a rewrite
that is not.

## 4. Test results

| Suite | Result |
|-------|--------|
| `cargo test --lib opt` | **188 passed**, 0 failed |
| `cargo test --lib opt::tripcount` | **7 passed** (incl. 300-run determinism) |
| `cargo test --test verify` | **107 passed**, 0 failed (12 new) |
| `cargo test --test metal_bench` | **11 passed**, 1 ignored (feature-gated) |
| `cargo build --bin jx` | clean, 0 warnings from `tripcount` |

New tests, by what they pin:

- **Witness cases** — `every_published_fact_replays`,
  `the_loop_nest_is_counted_outermost_first`,
  `the_published_bound_contains_the_true_accumulator_value` (the bound must
  contain 97 350 000, the kernel's own checksum — an independent oracle that
  the bound is not too tight), `the_declining_add_is_admitted`,
  `the_whole_kernel_corpus_stays_sound`.
- **Adversarial cases** — tampered `executions`, `increment`, `bound`, trip
  count, and a non-terminating guard are all rejected;
  `genuinely_overflowing_accumulator_is_not_admitted` proves the analysis
  *counts* the 10^10-execution loops (rather than bailing to `Top`) and still
  refuses the add; `an_uncounted_loop_publishes_nothing`.

## 5. Corpus coverage delta

Across the five pinned kernels, the analysis publishes **1** accumulator fact
(mandelbrot's `checksum`) and proves **13 of 13** add sites whose operand
intervals are known. The bridge's own interval analysis proves 12 of those; the
thirteenth — `checksum + k`, the site it declines on — is precisely what the
trip-count closure adds. **Delta: +1 admitted site, the declining one.**

Only mandelbrot declines with `i32 overflow not proven`; the other four decline
for unrelated reasons (`interval analysis did not converge` for spectral,
`only a packed-double buffer is admitted` for fannkuch/nbody).

## 6. The wiring gap — the fact is proven but not consumed

**The driver runs no `src/opt/**` pass.** `src/bin/jx.rs:968` calls
`llvm_entry::prepare(&lowered)` directly; `llvm_entry.rs` imports
`jx_ir::opt` only at `:100` (`use jx_ir::opt::t1_numeric::T1Fact;`), and no
driver path runs `t1_pass`/`t3_pass`/`fact_producers`/`tripcount`. Both files
are read-only for this agent, so the fact is proven in tests and the binary
still declines — verified above.

**The one-line driver change that closes it** (in `src/bin/jx.rs`, before the
`llvm_entry::prepare(&lowered)` call at `:968`):

```rust
let tc = jx_ir::opt::tripcount::analyze(&lowered);   // or per-function
```

plus feeding `tc.interval_at(block, v)` into the admission predicate at
`llvm_entry.rs:3287` (i.e. treat a proven interval as an `Iv::Range` before
`add_overflows` is evaluated). `TripCountResult::i32_add_is_overflow_free` is
already the exact predicate the bridge needs.

`tests/metal_bench.rs::the_declined_mandelbrot_add_is_proven_by_the_trip_count_analysis`
pins both halves of this: the binary still declines on `VReg(15) + VReg(1)`, and
the analysis proves exactly that site. When the driver is wired, that test keeps
passing and `kernels_the_bridge_declines_fall_back_without_a_crash` starts
skipping mandelbrot as admitted.

## 7. Invariants and measurements

- **5 kernel checksums unchanged** (binary md5 `3434e19aa3d36635188ade34f4cb9dad`):
  fib=832040, mandelbrot=97350000, spectral=0, fannkuch=-29539, nbody=-5902.
- **mandelbrot timing, best-of-5**: jx 1.17 s, node v22.23.5 0.33 s — unchanged
  from before this work (1.18 s), as expected: no driver path runs the analysis.
- **No SIGSEGV/SIGABRT**; declines exit 1 with a diagnostic and print nothing.
- No `eprintln!`/`println!`/`panic!` outside `#[cfg(test)]` in the new module.

## 8. test262 gate

`python3 reports/t262_verify/regress_gate.py` → `VERDICT: REGRESSION`,
50 newly-failing scenarios, **0 kernel mismatches**.

**Not caused by this change.** Evidence:

1. `tripcount` is referenced by exactly one line in the whole tree —
   `src/opt/mod.rs:26: pub mod tripcount;`. Nothing calls `analyze`; there is no
   auto-registration mechanism (no `inventory`/`linkme`/`distributed_slice`).
2. The regressions are all in `language/expressions/**` (compound-assignment,
   division, dynamic-import, super, class) and `language/statements/{with,using}`
   — parser/lowering territory this change does not touch.
3. `regression_baseline.txt` was written 2026-11-28 10:11. Two other agents
   edited `src/bin/jx/llvm_entry.rs` (13:10) and `src/backend/llvm/builder.rs`
   (17:06) today, after the baseline — their in-flight work explains the delta.
4. All five kernel checksums pass on the current binary.

Per the task brief, the other agents' WIP reds are to be ignored.

## 9. Note on a one-off test flake

`the_loop_nest_is_counted_outermost_first` failed once, during a run where two
`cargo` invocations shared `/mnt/sharedata/cargo-target` concurrently (one
rebuilding the lib rlib while the other linked the integration-test binary). It
passes in isolation and across 5 consecutive sequential full-suite runs, and
`the_analysis_is_deterministic_across_repeated_runs` (300 runs) confirms the
analysis itself is order-independent — loop discovery collects headers through a
`HashMap`, but the subsequent sort key `(dom_depth, header)` is a total order.
Lesson recorded: do not run two `cargo` commands against the same target dir in
parallel.