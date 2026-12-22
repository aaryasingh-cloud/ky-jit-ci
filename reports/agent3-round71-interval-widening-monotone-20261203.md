# Round 71 — the interval widening is now a widen-only lattice, and it terminates

Date: 2026-12-03
Owner: agent 3 (Metal / native path)
Files touched: `src/bin/jx/llvm_entry.rs` (production + 8 unit tests),
`tests/metal_bench.rs` (2 end-to-end tests, ~180 lines). No other `src/` file.

## 1. What was asked

Make the Metal scalar-bridge interval solver's `widen_moved` monotone — a
widen-only lattice that never shrinks a bound and widens upward to `TOP` on
conflict, per the existing policy — so that the nested-loop reproduction family
and the real `bench/jx/spectral.js` either admit or decline with a *precise*
reason, keeping `IV_BUDGET` fail-closed. Then remove the duplicated `view_one`
call that re-ran the whole analysis just to read back an error, and re-measure
admission.

## 2. Root cause: three defects, not one

The reported symptom — a nested-loop family that admits at some bounds and
declines with "interval analysis did not converge" at others — turned out to
have three independent causes. Fixing only the one that was asked for was not
enough, and fixing it alone *regressed* `mandelbrot`.

### 2.1 `widen_moved` kept the candidate's value for the bound that did not move

The old body was

```rust
let lo = if n.lo < o.lo { thresh_below(n.lo) } else { n.lo };
let hi = if n.hi > o.hi { thresh_above(n.hi) } else { n.hi };
```

so a bound that did not move past `old` took `new`'s value. The join that feeds
`widen_moved` is recomputed from predecessors whose states are all *narrower*
than the widened one, so it routinely lands back below the threshold the
previous widening jumped to — and the old body threw that threshold away. The
in-state was therefore not monotone and the fixpoint oscillated. Confirmed
empirically before the fix: block 1's slot 0 stepped `[50,49435] → [50,65536]
→ [50,49438] → …` and burned the whole 1M-visit budget.

Fix: keep `old`'s bound unless the candidate moved past it, and fall back to
`Rng::TOP` if the widened pair somehow fails to contain `old` (the pre-existing
policy). The result is now a superset of *both* arguments.

### 2.2 `bin_range` manufactured a non-empty range out of an infeasible path

`Rng`'s own contract says `lo > hi` is the empty interval and "acts as bottom
in the join" — but the join was the *only* place that honoured it. An inverted
range that reached the arithmetic stopped being empty:

| expression | result |
|------------|--------|
| `[50,-1] + [0,0]` | `[50,-1]` — still empty |
| `[50,-1] * [0,0]` | `[0,0]` — **non-empty** |
| `[50,-1] * [-1,-1]` | `[-50,1]` — **non-empty** |

A non-empty range that no execution can produce is not an approximation of
anything. In `spectral` it was the whole bug: `N` is the constant `50`, and a
refinement on the loop-exit arm inverted it to `[50,49]`; that inverted range
was multiplied, came back non-empty, and crept — so no guard could ever pin it.
The trace showed `b30 arg=2 [50,0]` growing to `[50,49464]` and beyond.

Fix: `bin_range` returns the empty operand when either operand is empty. It
returns the *empty range* rather than `Bot`, which keeps the unreachability
visible to `edge_dead` — that visibility is load-bearing (see 2.4).

### 2.3 The widening overshoot had no fixed point, and nothing stopped the cycle

A threshold sits above the least fixpoint, so the next join falls back below
it; the join then climbs again and the bound is widened again. That cycle has
no fixed point. `spectral`'s `N` was not pinned by any guard, so it could never
escape.

Fix: a bound is **locked on its second widening** — from then on it may only
grow (`iv_join(acc, old)`). Locking on the *second* widening rather than the
first is what keeps the legitimate case: a bound widened once and then pinned
by its own guard falls back to the pinned value and stays there, which is the
tightest answer the analysis can give.

### 2.4 What was tried and rejected

Normalizing an empty range to `Iv::Bot` at the point of creation (in `refine`
and `iv_join`). This fixed `spectral` and the reproduction family, but it
**regressed `mandelbrot`** and made a guarded nested loop non-convergent. The
reason is that `edge_dead` reads the *raw* refined range to decide an edge is
infeasible, and a `Bot` operand answers "unproven" rather than "infeasible" —
so the normalization silently stopped unreachability from propagating, and a
join that used to drop a dead predecessor's contribution kept it. The
`bin_range` fix (2.2) achieves the same pollution removal without touching
that propagation, which is why it is the one that landed.

An unconditional clamp (locking on the *first* widening) was also tried. It
fixed everything except `mandelbrot`, which then declined with
`i32 overflow not proven … ra=Rng { lo: 0, hi: 2147483647 }` — the overshoot
locked at `TOP` where the guard-pinned fall-back used to discharge the proof.
That is what motivated the second-strike rule.

## 3. The duplicated `view_one` call

`view`'s signature fixpoint called `view_one` twice with identical arguments:
once as `let Ok(pair) = view_one(…) else { … }`, and again inside the `else`
arm purely to recover the `Err` string via `unwrap_err()`. That repeated the
whole interval analysis, the fact production and the PC-SSA build for a string
the first call had already produced. It is now a single `match` that carries
the error out of the same result the success path discards.

## 4. What landed

| Change | File | Nature |
|--------|------|--------|
| `widen_moved` is widen-only | `llvm_entry.rs:901` | superset of both arguments |
| `bin_range` refuses to manufacture a range from an empty operand | `llvm_entry.rs:625` | soundness |
| Second-widening lock | `llvm_entry.rs:1526` | termination |
| `widened` per-name counter | `llvm_entry.rs:1320` | bookkeeping |
| `view_one` called once | `llvm_entry.rs:7033` | dedup |
| 8 unit tests (`widening_tests`) | `llvm_entry.rs:9961` | invariants |
| 2 end-to-end tests (`interval_widening_monotone`) | `metal_bench.rs:1900` | behaviour |

## 5. Verification

| Check | Result |
|-------|--------|
| `cargo build --bin jx` | clean (1 pre-existing dead-code warning, `build_fact_index`, test-only) |
| `cargo test --features llvm-backend --test metal_bench` | **31 passed / 0 failed / 1 ignored** |
| `cargo test --bin jx` | 74 passed, 1 pre-existing failure (`eshost_error_tests::final_jx_error_chain_matches_eshost_regex`, in forbidden `src/bin/jx.rs`, documented since Round 65) |
| `cargo test --bin jx widening_tests` | 8 passed |
| `backend::llvm` / `backend::mssa` / `backend::metal_dispatch` | 90 / 80 / 40 passed |
| `metal_adversarial` / `metal_gates` / `metal_harness` / `metal_multifn` / `metal_c1` | 18 / 7 / 17 / 7 / 9 passed |
| `tests/verify` (dps_facts) | 324 passed |
| 5 kernels vs node v22.23.5 | fib=832040, mandelbrot=97350000, spectral=0, fannkuch=-29539, nbody=-5902 — all exact |
| `regress_gate.py` | PASS=1092 FAIL=8 (99.27%), newly-failing **0**, kernel mismatches **0**, VERDICT OK (3 newly-passing, all other agents' VM work) |

`cargo test --lib` cannot see this change at all: `llvm_entry.rs` is
`#[path="jx/llvm_entry.rs"] mod llvm_entry;` inside `src/bin/jx.rs` only. The
44 `cargo test --lib` failures are other agents' domains (`backend::x86_64` 45,
`frontend::parser` 24, `vm::taxonomy` 6, `tiers::t1_speculative` 3,
`frontend::tests` 3) plus 6 VM-path `tests/collections.rs` failures.

## 6. Admission delta

### 6.1 The reproduction families

Both nested-loop families now admit at **every** bound, and every one agrees
with `vm-only` and `reference-only` bit for bit:

| family | bounds | before | after |
|--------|--------|--------|-------|
| plain (`s = s + (i*N + j)`) | 2, 3, 4, 5, 6 | 2, 3, 6 admit; **4, 5 "did not converge"** | all admit |
| guarded (`if (b < 0) { b = -b; }`) | 3, 4, 5 | 3 declines; 4, 5 admit | all admit |

### 6.2 `spectral`

`spectral` is still declined — the bridge does not model its array allocation —
but the decline is now the gate that actually refuses it:

```
before: jx: Metal scalar bridge: interval analysis did not converge
after:  jx: Metal scalar bridge: array allocation is not a private stack buffer
        AllocArray { elem_kind: PackedDouble, length: VReg(1) }
```

"Did not converge" was never a reason. It was the sound but uninformative
outcome of an iteration that could not terminate, and it hid the real refusal
behind a budget.

### 6.3 The 223-file corpus

| class | before | after |
|-------|--------|-------|
| completed | 10 | 10 |
| legacy-ssa-gate | 82 | 82 |
| cap-blocked | 0 | 0 |
| other-decline | 131 | 131 |

**Admission delta: 0.** The per-file decline reasons were also captured and
compared: identical, and **zero** files in the corpus decline with "did not
converge".

### 6.4 Kernel admission under `--tier=metal-only`

| kernel | before | after |
|--------|--------|-------|
| fib | admits (832040) | admits (832040) |
| mandelbrot | admits (97350000) | admits (97350000) |
| spectral | "did not converge" | declines: array gate |
| fannkuch | declines: array gate | declines: array gate |
| nbody | declines: array gate | declines: array gate |

No admission was lost and none was gained. The two admitted kernels still
admit, with their frozen checksums.

## 7. Soundness argument

* `widen_moved(old, new) ⊇ old ⊔ new` for every lattice pair — pinned by
  `widen_moved_never_shrinks_either_side`, which sweeps the whole corpus of
  interesting values including the thresholds themselves, not a hand-picked
  few.
* `bin_range` returning the empty operand for an empty operand is the
  tightest correct answer: the operation sits on a path the refinement proved
  infeasible, so no execution produces its result.
* The second-widening lock only ever raises a bound, and the least fixpoint is
  the tightest over-approximation of the values that can arrive — so anything
  above it is still an over-approximation. The translator consumes an
  over-approximation only in order to *refuse*.
* `IV_BUDGET` is untouched and still fail-closed: a program that cannot settle
  within it is declined, never guessed.
* The widening pass is still only ever reached after the exact pass has already
  failed, so no admitted program is widened.

## 8. Known remaining limits

* The second-strike rule is a heuristic about *when* to lock, not a proof that
  the locked value is the least fixpoint. It is sound (over-approximation) but
  it can be coarser than necessary for a bound that widens twice and is then
  pinned by a guard. No corpus file hits that case.
* `spectral`'s decline is now precise but it is still a decline. Admitting it
  needs the array-allocation gate relaxed, which is a separate piece of work
  and not a widening question.
* The `Rng` doc comment still says an empty interval "acts as bottom in the
  join". That is now true in the join *and* in `bin_range`; `edge_dead` reads
  the raw refined range and is documented to do so.