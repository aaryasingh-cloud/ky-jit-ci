# Round 66 — the fact-driven DPS side channel is wired into admission

Date: 2026-12-03
Owner: agent 3 (Metal / native path)
Files touched: `src/bin/jx/llvm_entry.rs`, `tests/metal_bench.rs`

## 1. What landed

`src/ir/summary/dps.rs` has carried a second planner since it landed:
`plan_dps_with_facts` / `verify_dps_facts` / `DpsFactPlan`. It had **zero
production callers**. This round wires it into `llvm_entry`'s admission as a
*side channel*: the producer's facts are offered to the planner as a second,
independently re-witnessed basis, and the plan they produce replaces the plain
one only when it verifies and the bridge can conform to it.

The shape of the change is two planners and one winner:

```
derive_dps_plan(units, policy, world, basis)
  ├─ (1) plan_dps            → hash-check → verify_dps_plan      [always]
  └─ (2) fact_driven_plan    → plan_dps_with_facts
                             → hash-check (plan + fact_hash)
                             → verify_dps_facts
                             → conform_to_plan_all
        accepted ⟹ (plan, Some(fact_plan))
        refused ⟹ (plain plan from (1), None)      ← fail-closed, never an Err
```

`(1)` runs first and unconditionally, so the fallback is **always a verified
plan**. A refusal anywhere inside `(2)` is not an error — it is the behaviour
the bridge had before the side channel was wired in.

### The exact shortcut

`fact_driven_plan` returns `None` before doing any work when no unit has a
non-empty `produced`. That shortcut is exact rather than optimistic:
`plan_dps_with_facts` plans a function with no established fact from
`working_facts(input)`, and `working_facts` is idempotent, so the resulting main
plan is byte-identical to `plan_dps`'s. When no unit has a produced fact the two
planners provably agree, and running the side channel would only re-derive the
same plan at the cost of a second verification pass.

### What the bridge declares to the planner

The bridge declares **no T2 property site and no T3 call site**. Its
fixed-offset field accesses and its direct calls stand on its own whole-program
verification — shape state and the closed-world callee rule — not on a grammar
`Fact`, and a site invented at the boundary would be a claim the producer never
made. `property_sites` and `call_sites` are empty `Vec::new()`.

### `conform_to_plan` — three rules, all fail-closed

| # | Rule | Failure mode |
|---|------|--------------|
| 1 | Every op the bridge inlined under a T1 licence must be planned `Direct` | unit declines, JX-VM runs |
| 2 | **Widened**: every witness a `Direct` entry cites — the inlined ones *and the rest* — must be one the bridge produced | unit declines |
| 3 | **New**: every `Direct` *site* in the fact side plan must be a lowering the bridge performs | unit declines |

Rule 2 was widened from "the citations of the ops the bridge inlined" to "the
citations of every `Direct` entry". The narrow form keeps the bridge's own
lowering honest but not the *plan* honest: a `Direct` entry for an op the bridge
did not inline is never acted on here, yet it is still a recorded claim that a
proof exists, and the plan is an artifact other consumers read (F3).

This matters concretely. The producer's facts live in the PC-SSA image's
`ValueId` namespace and the view's in its own sparse `nid`-counter namespace, so
a coincidental id collision can hand an op a fact about a *different* value.
Refusing the citation wherever it appears — not only where the bridge acts on it
— is what makes that collision fail closed instead of silently publishing an
unbacked proof. The plain plan is untouched: every fact it cites is drawn from
`working_facts(witness.facts)`, so its citations are backed by construction.

Rule 3 is the same F3 failure one level up. The bridge declares no property or
call site, so a `Direct` site entry names a specialization the image does not
contain.

### Monotonicity

`check_t1_facts` is monotone, so adding facts can only turn `HelperCall` into
`Direct`. The only new risk the side channel introduces is therefore *extra
unbacked citations*, never a lost admission — which is exactly what rules 2
and 3 refuse.

## 2. Tests

Ten new tests, all green.

**Unit, in `src/bin/jx/llvm_entry.rs` (`mod dps_admission_tests`)** — 14/14 green:

| Test | Pins |
|------|------|
| `the_fact_side_channel_drives_the_plan_when_it_verifies` | the side channel is genuinely in force: producer emits facts, `plan_dps_with_facts` runs, the returned plan is integral and still licenses every inlined op |
| `a_tampered_fact_hash_refuses_the_side_channel` | tampered `fact_hash` ⟹ decline; untampered control asserted first, so the tamper proves something |
| `a_missing_fact_basis_keeps_the_plain_plan` | no basis ⟹ byte-identical plain plan |
| `an_empty_producer_output_keeps_the_plain_plan` | empty `produced` ⟹ side channel not run |
| `a_direct_site_the_bridge_does_not_lower_declines` | rule 3 |
| `an_unbacked_citation_on_an_uninlined_op_declines` | widened rule 2 |

**Integration, in `tests/metal_bench.rs` (`mod fact_side_channel`)** — 18/18 green
for the file:

| Test | Pins |
|------|------|
| `an_admitted_program_computes_the_same_number_on_every_path` | metal == vm == reference on the shape the producer emits constant facts for |
| `the_admitted_kernels_still_print_the_frozen_checksums` | fib=832040, mandelbrot=97350000 with the side channel in force |
| `the_declined_kernels_still_decline_with_a_named_gate` | spectral/fannkuch/nbody exit 1, name a gate, print nothing |
| `a_property_program_the_world_policy_does_not_match_still_declines` | the F6 case: shape facts encode process-local identities, so without a world match the planner establishes nothing |

One pre-existing test was repaired rather than left flaky.
`dps_plan_refuses_an_unestablished_witness` hand-built a plan covering only
*one* of several inlined ops, so rule 1's "did not adjudicate" fired depending
on `HashSet` iteration order — the test failed for the wrong reason, or passed,
at random. It now builds a plan that adjudicates every inlined op and puts the
bogus citation on one of them, so the refusal is unambiguously about the
citation. The assertion is unchanged and the check it exercises is unchanged.

## 3. Corpus measurement — the delta is exactly 0

`--tier=metal-only`, from the ir root, against the final binary
(sha256 `0a018e1b4326c43ec2d735e6bc7e4b7a94b41f3b6b134959337db07ae7d8f304`):

| Corpus | completed | legacy-ssa-gate | other-decline | cap-blocked |
|--------|-----------|-----------------|---------------|-------------|
| 223-file, before | 10 | 82 | 131 | 0 |
| 223-file, after | 10 | 82 | 131 | 0 |

Per-file classification diff is **empty in both directions** — all 223 files
classify identically.

The mechanism, stated honestly: the namespace-safe path is the existing
`FactIndex`, which the bridge's own admission already reads. The side channel's
additions live in the PC-SSA image's `ValueId` namespace, and the view's facts
live in its own, so a coincidental collision is precisely what widened rule 2
refuses — the side channel's evidence is, by construction, not backable at the
view boundary for these programs. It is wired, verified, and fail-closed; it
admits nothing new in this corpus. A future round that unifies the two
namespaces would be the one to re-measure.

The 60-shape corpus the Round-65 report measured no longer exists on disk; only
the 223-file corpus was re-measured.

## 4. Verification

| Check | Result |
|-------|--------|
| `cargo build --bin jx` | clean |
| `cargo test --bin jx dps_admission` | 14 passed, 0 failed |
| `cargo test --test metal_bench` | 18 passed, 0 failed, 1 ignored |
| 5 kernels vs node v22.23.5 | all MATCH |
| `regress_gate.py` | PASS=1091 FAIL=9, 99.18%, kernel mismatches 0 |

Kernel checksums, unchanged (BASELINE.md §5.1):

```
fib=832040  mandelbrot=97350000  spectral=0  fannkuch=-29539  nbody=-5902
```

### Reds that are not mine

Three other agents are concurrently editing `src/vm/**`, `src/frontend/**`,
`src/lower/**`, `src/runtime/**`, `src/gc/**`, `src/ir/pcssa/spp_adapter.rs`,
`src/verify/spp.rs`, `src/backend/llvm/debug.rs` and `src/bin/jx.rs`. Every red
below reproduces on a path my change does not touch:

- **`cargo test --lib backend`: 15 failures, all `backend::x86_64::simd`** —
  every one panics with `parse: "1:121: Illegal return statement"` from
  `src/frontend/parser.rs:883`. The frontend agent's parser now rejects a
  construct the SIMD fixtures use. `src/backend/**` is not my file.
- **`cargo test --bin jx`: 1 failure,
  `eshost_error_tests::final_jx_error_chain_matches_eshost_regex`** — asserts
  `"x is not a function"` but `eshost_match` now yields a trailing space. The
  test and the helper are both in `src/bin/jx.rs`, which I do not own.
- **`regress_gate.py`: VERDICT REGRESSION, 1 newly-failing** —
  `.../class/subclass/builtin-objects/GeneratorFunction/regular-subclassing.js`.
  It fails on `--tier=vm-only` with `vm: TypeError: Undefined is not a
  function`, and `--tier=metal-only` declines it at the legacy SSA gate
  (`function «gen» is async/generator/private, not lowered by the SSA path`)
  *before any DPS planning*. `typeof GeneratorFunction` is `undefined` in the
  current binary; that global is installed by `src/vm/ops_async.rs` and
  `src/vm/ops_calls.rs`. `llvm_entry` is reachable only through
  `llvm_entry::prepare` at `src/bin/jx.rs:811`, the Metal path. The gate also
  reports 3 newly-passing tests and 0 kernel mismatches.

## 5. What this round does not claim

- It does not claim a Metal admission lift. The measured delta is 0 (§3).
- It does not claim the side channel's evidence is usable at the view boundary
  today. It is wired, verified and fail-closed; unifying the two `ValueId`
  namespaces is the prerequisite for it to admit anything, and that is a
  separate change with its own soundness argument.
- It does not touch `src/vm/**`, `src/frontend/**`, `src/lower/**`,
  `src/runtime/**`, `src/gc/**`, `src/ir/**`, `src/backend/**`,
  `src/artifact/**`, `src/opt/**`, `src/verify/spp.rs`,
  `src/ir/pcssa/spp_adapter.rs`, `src/spp_bridge.rs`, `src/bin/jx.rs`,
  `Cargo.toml`, or any other agent's test file.