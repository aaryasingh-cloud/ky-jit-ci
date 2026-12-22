# Round 67 — the two `ValueId` namespaces are unified by an explicit bijection

Date: 2026-12-03
Owner: agent 3 (Metal / native path)
Files touched: `src/bin/jx/llvm_entry.rs`, `tests/metal_bench.rs`

## 1. What landed

Round 66 wired the fact-driven DPS side channel into admission and widened
`conform_to_plan` rule 2 to every `Direct` entry, then measured a delta of
exactly 0 and said why: the producer's facts live in the PC-SSA image's
`ValueId` namespace and the view's in its own, so a coincidental id collision
can hand an op a fact about a *different* value. Refusing the citation was the
right call, but it refused the producer's evidence *everywhere*, including
where it was legitimate.

This round removes the collision instead of refusing around it. The bridge now
records, at view construction, an explicit **total injective bijection** from
the image's value ids to the view's, and translates the fact plan's established
facts through it once — into the numbering the plan is read in — before any
citation is checked.

```
view_one(f, …)                       → (PcssaFunctionView, DpsWitness)
  ├─ image_to_view: HashMap<u32, ValueId>      built during the same
  │                                          traversal that allocates view ids
  └─ check_value_bijection(map, image_values)  total + injective, or the
                                               unit declines

conform_to_plan(view, witness, plan, fid, fact_plan)   rule 2
  producer := witness.producer_facts(fp)   ← fp.established, translated
                                               image → view through the map
  for every Direct entry, every citation f:
      backs_citation(f, producer)  ==  witness.facts.contains(f)
                                    || producer.contains(f)        (both V-ns)
```

### Where the map lives, and why

`PcssaFunctionView` is defined in `src/backend/mssa.rs`, which this round does
not own and which is read by consumers that have no business knowing about
image numbering. The map therefore lives in `DpsWitness`
(`llvm_entry.rs:175`), which `conform_to_plan` already receives — the
translation happens at the one place both namespaces meet.

### The injectivity argument

Two numberings are assigned in the same order from different counters:

| | Image (`build_fact_basis`, `llvm_entry.rs:1956`) | View (`view_one`, `llvm_entry.rs:4307`) |
|---|---|---|
| counter | `next_id: u32 = 1`, dense | `nid`, shared with `InstId`/`ParamId`/`PhiId`/`ConstantId`, sparse |
| order | per block: each param `k`, then each op `vreg = params.len() + i` | per block: each param, then each op |
| result | dense `1..=image_values` | sparse, but one fresh id per value, never reused |

Both walks visit exactly the image's values, block by block, parameters before
ops, so the k-th image value and the k-th view `ValueId` allocated denote the
same Braun definition. That gives a bijection **by construction** — but what is
*not* by construction is that the two traversals really did walk the same values
in the same order, so both properties are checked and a violation declines the
unit (`check_value_bijection`, `llvm_entry.rs:230`):

- **total**: `map.len() == image_values` and every `k in 1..=image_values` is
  present. A hole is *conservative* — the missing id translates nothing, which
  can only make a citation check stricter — but it is still refused, because a
  map that silently misses values is a map nobody verified.
- **injective**: no view id appears twice. This one is an error rather than a
  dropped fact: sending two image ids to one view id is exactly the confusion
  that would read a fact about one value as a fact about another, which is the
  failure the whole mechanism exists to prevent.

### Translation, and what it is applied to

`project_fact_to_t1` (`llvm_entry.rs:185`) is a local mirror of
`dps.rs::project_to_t1`, which is private; it covers the projectable families
(`NonNull`, `ExactInteger`, `IntRange`, `InBounds`, `StableBacking`, `NoAlias`)
and returns `None` for the rest, so an untranslatable fact is simply absent.
`to_view_ns` (`llvm_entry.rs:202`) re-keys each subject through the map.

The translated set is built from the fact plan's **`established` list**, not the
raw producer output (`producer_facts`, `llvm_entry.rs:273`). That list is what
survived the planner's own gate — per-family witness replay plus the validity
check (dominance, effect preservation, world dependency, GC safety) — and
`verify_dps_facts` re-derived it independently before the bridge reads it.
Translating the gate's output rather than the producer's keeps that check.

`backs_citation` (`llvm_entry.rs:306`) is then a single membership test in the
view namespace: the bridge's own facts, or the translated producer facts,
established exactly that fact about exactly that view value. There is no
reverse translation — a citation is never re-read in the image's numbering,
because matching the two numerically is the confusion being removed.

### Fail-closed behaviour, unchanged in spirit

- an unmapped subject ⟹ the fact is absent ⟹ the citation is refused;
- a non-injective map ⟹ the unit declines at construction, before any plan;
- a citation that only a *numerically coincident* image id would back ⟹ refused
  (this is Round 66's rule 2, now with a real check underneath it);
- the plain plan is untouched: its citations are drawn from
  `working_facts(witness.facts)`, so they are backed by construction.

## 2. Tests

**Unit, in `src/bin/jx/llvm_entry.rs` (`mod dps_admission_tests`)** — 18/18
green (14 pre-existing + 4 new):

| Test | Pins |
|------|------|
| `a_producer_fact_translated_through_the_bijection_backs_its_citation` | a fact about image value `k` backs a citation about view value `image_to_view[k]`; the control asserts the bridge did *not* establish that fact itself, so only the translation can back it |
| `a_citation_read_in_the_wrong_namespace_declines` | the same fact read as a bare number — image `k` taken for view `k` — backs nothing |
| `a_producer_fact_about_an_unmapped_value_backs_nothing` | a fact about a value the view does not have is dropped, not guessed at |
| `the_value_bijection_is_total_and_injective_and_a_corruption_is_refused` | the recorded map is a bijection; a hole, an alias and a short map are each refused |

The family under test is `NonNull`, chosen deliberately: the bridge's own
analyses only ever insert `ExactInteger` and `IntRange` into `witness.facts`
(`llvm_entry.rs:5878`), so a `NonNull` citation can be backed *only* by the
translation. Each test asserts that control first, so a pass is attributable to
the bijection and not to the bridge's own evidence.

The collision is asserted rather than assumed: `colliding_pair` finds an image
value whose view counterpart is numbered differently and the tests assert
`v.0 != k`. The two counters are drawn differently (dense from 1 vs. sparse from
a shared counter), so they disagree in general — a fixture where they never
disagreed would make every test above pass vacuously.

**Integration, in `tests/metal_bench.rs` (`mod fact_side_channel`)** — 21 passed,
1 ignored (18 pre-existing + 3 new):

| Test | Pins |
|------|------|
| `an_admitted_loop_computes_the_same_number_on_every_path` | a `while` loop over a float accumulator: metal == vm == reference |
| `an_admitted_nested_loop_computes_the_same_number_on_every_path` | two levels of block parameters, so the divergence compounds; same answer on every path |
| `the_wider_citation_rule_loses_no_admission` | the widened rule 2 covers *every* `Direct` entry, so it could in principle refuse a unit the plain plan admitted — the admission set is pinned: straight-line integer arithmetic, a loop, a nested loop and recursion through a direct call, each admitted and answering correctly |

The loop programs are the load-bearing ones. A non-entry block parameter costs
the image one id and the view three (the value, its placeholder instruction and
its φ), so a loop's iteration variable is precisely where the two numberings
diverge — and precisely where a fact about it is worth translating.

## 3. Corpus measurement — the delta is exactly 0

`--tier=metal-only`, from the ir root, against the final binary
(sha256 `4cb61bda0980f83391c424228b8e9df771578ba25bcbf5c1c92fc282047eb0de`):

| Corpus | completed | legacy-ssa-gate | other-decline | cap-blocked |
|--------|-----------|-----------------|---------------|-------------|
| 223-file, before (Round 66) | 10 | 82 | 131 | 0 |
| 223-file, after | 10 | 82 | 131 | 0 |

Per-file classification diff is **empty in both directions** — all 223 files
classify identically.

Stated honestly: the bijection makes the side channel *sound* at the view
boundary, not *productive*. For these programs the producer still establishes
nothing the bridge can act on — its shape and own-property facts encode
process-local identities (F6), so without an established world match the
planner establishes nothing from them, and the numeric facts it does emit were
already in the view namespace via `FactIndex`. The mechanism is now correct
where it was previously merely fail-closed; it admits nothing new here, and the
next lift needs a producer fact that survives the gate *and* names a value the
view has.

The 60-shape corpus the Round-65 report measured no longer exists on disk; only
the 223-file corpus was re-measured.

## 4. Verification

| Check | Result |
|-------|--------|
| `cargo build --bin jx` | clean (1 pre-existing dead-code warning, `build_fact_index`, test-only) |
| `cargo test --bin jx dps_admission` | 18 passed, 0 failed |
| `cargo test --test metal_bench` | 21 passed, 0 failed, 1 ignored |
| `cargo test --lib backend::mssa` | 80 passed, 0 failed |
| 5 kernels vs node v22.23.5 | all MATCH |
| `regress_gate.py` | PASS=1092 FAIL=8, 99.27%, newly-failing 0, newly-passing 3, kernel mismatches 0, VERDICT OK |

Kernel checksums, unchanged (BASELINE.md §5.1):

```
fib=832040  mandelbrot=97350000  spectral=0  fannkuch=-29539  nbody=-5902
```

The gate is one test better than the Round-66 baseline (1091/9 → 1092/8); the
three newly-passing tests are `async-generator/eval-body-proto-realm.js`,
`less-than/S11.8.1_A4.12_T1.js` and `tagged-template/cache-realm.js`, all on
the VM path, and the Round-66 newly-failing generator-subclassing regression
has cleared.

### Reds that are not mine

`cargo test --lib backend` reports 370 passed / 15 failed. Every failure is in
`backend::x86_64::simd` or `backend::x86_64::kernel_spill_counts_are_pinned`,
and each panics with `parse: "1:121: Illegal return statement"` raised from
`src/backend/x86_64.rs:17213` — the frontend agent's parser rejecting a
construct the SIMD fixtures use. `src/backend/**` and `src/frontend/**` are not
my files; `backend::mssa` (the module this round's view code feeds) is 80/80
green.

## 5. What this round does not claim

- It does not claim a Metal admission lift. The measured delta is 0 (§3).
- It does not claim the producer's facts now license anything new. It claims the
  crossing between the two `ValueId` namespaces is now an explicit, checked
  bijection rather than a numeric coincidence, so a fact that *is* backed can
  be recognised as backed and one that is not is refused.
- It does not touch `src/vm/**`, `src/frontend/**`, `src/lower/**`,
  `src/runtime/**`, `src/gc/**`, `src/ir/**`, `src/backend/**`,
  `src/artifact/**`, `src/opt/**`, `src/ssa/*`, `src/reference/**`,
  `src/spp_bridge.rs`, `src/bin/jx.rs`, `src/bin/jx/**` (other than
  `llvm_entry.rs`), `Cargo.toml`, or any other agent's test file.