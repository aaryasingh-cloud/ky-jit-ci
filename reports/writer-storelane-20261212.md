# STATUS — VM Tier-0 SetPropConst store lane (per-store probe reduction)

**Date:** 2026-12-12 · **Area:** `src/vm/ops_objects.rs`, `tests/vm_bytecode.rs`
· **Verdict:** change lands, gate VERDICT OK, 0 newly-failing, kernels exact,
full suite 104,193/104,193 compared with **0 real pass→fail** (4 timing flakes
in RegExp property-escapes, proven against the baseline arm — §5),
Object/Array/Reflect diff=0, unit tests 116/116.

---

## 1. Attribution (perf record, `taskset -c 10`, `--tier=vm-only`)

Richards-50k, frozen baseline binary (`sha256 89d9e42d…`), 9K cycle samples:

| symbol | self | note |
|---|---|---|
| `Interpreter::decoded_epoch` | 21.76% | dispatch loop; the store fast path is inlined here |
| `Interpreter::epoch_delegate` | 5.55% | canonical re-entry for non-inlined ops |
| `Interpreter::ic_own_load_core` | 4.28% | load-lane site-IC probe |
| `ops_classes::vm_get_until_proxy_prechecked` | 3.97% | get-prop walk |
| hashbrown `get_inner::<PropertyAttrQuery>` | **3.90%** | the `property_attrs` writability probe |
| `ic::vm_ic::InlineCacheSlot::lookup` | 3.69% | IC key compare (load + store) |
| `ops_calls::prepare_call_body` | 3.32% | |
| `runtime::value::Heap::object_at` | 3.17% | |
| `Interpreter::ic_own_store_core` | **1.80%** | store-lane site-IC probe |
| `ops_objects::cached_own_field_slot` | 1.58% (+1.17% TLS closure) | per-shape slot cache |
| `__memcmp_avx2_movbe` | 1.77% | |

Opcode census (`JX_VM_OPCOUNTS`): `SetPropConst` = 7,510,128 (11.34% of ops),
`GetPropConst` = 8,645,193. IC census (`JX_PROPERTY_IC_STATS`):
`direct_stores=7,510,011` — i.e. **every** SetPropConst resolves through a
fast lane; only 117 reach the deep generic `[[Set]]`, and `JX_SHAPE_TRANSITION`
shows 290 hits / 285 misses, so shape-transition adds are ~575 of 7.5M stores.

**Reading.** The Richards store lane is served by the per-bytecode-site IC
(`ic_own_store_core` + the `property_attrs` probe + `InlineCacheSlot::lookup`),
which lives in `src/vm/interpreter.rs`, `src/ic/vm_ic.rs` and
`src/vm/fast_hash.rs` — all **read-only for this task**. The site IC runs at a
99.9987% hit rate (16.15M probes, 207 misses), so the generic `[[Set]]` in
`ops_objects.rs` (`vm_set_prop` → `set_prop_object` → `shape_transition_add`)
is reached only ~700 times per run. Richards per-store cost is therefore not
attributable to any function this task owns; the lanes this task owns are the
ones the site IC *falls back to* (and the add path).

---

## 2. Change

### Landed — `set_prop_object`: one shape borrow, one fewer per-store probe

The own-data store tail used to run **two** independent per-store lookups: a
`get_shape` + `cached_own_field_slot` scan for the slot, and a separate
`arguments_map(o)` hash probe for the mapped-arguments sidecar. The probe is
now folded into the same shape borrow and gated behind the shape-name proof
the load lane already relies on: a mapped-arguments entry is only ever created
for an object whose shape name is `"Arguments"` (`vm_make_arguments` is the
sole writer; GC forwarding preserves the shape name), so one name test answers
"not special" for every other receiver — byte-for-byte the answer the probe
would have returned, without the hash, the table walk or the second heap
resolution.

```rust
let plan = self.heap.get_shape(shape_id).and_then(|s| {
    let slot = cached_own_field_slot(&self.heap, s, storage)?;
    let mapped = s.name == "Arguments" && self.heap.arguments_map(o).is_some();
    Some((slot, mapped))
});
```

### Measured and REJECTED — a borrowed-operand fast lane at the top of `vm_set_prop`

The load lane has one (`vm_get_prop_ref` takes `try_fast_ordinary_own_load_name`
before `prop_key` allocates the key); the store lane did not. The twin was
implemented, measured, and **dropped**, because the measurement says it cannot
pay for itself:

* it never fires on any probe. Richards' stores are served by the site IC
  (§1); computed-key stores (`o[k] = v`) route through `SetElem` →
  `vm_set_until_proxy` → `vm_set_prop_walk`, whose own fast lane already
  answers them before `vm_set_prop` is reached (verified: `direct_stores` is
  identical with and without the lane).
* where it does run — the ~85K shape-transition adds of a store-heavy probe —
  it is a *declining* guard: `vm_fast_ordinary_own_store_slot` resolves the
  shape, the env-record predicate and the own-slot scan only to answer "no
  slot". That cost **+0.53% instructions** on the store-heavy probe and
  *reduced* the win the landed change delivers on computed-key stores.

The A/B below carries both arms so the decision is auditable: `treat2` =
lane + landed change, `treat3` = landed change only (shipped).

---

## 3. A/B — frozen pair, min-of-5, interleaved

Both binaries built from one frozen snapshot of the crate
(`/tmp/opencode/writer-storelane/frozen`); the only delta is the patched file.
The frozen tree was verified with `diff -rq` against the live tree: the sole
differences are three sibling-owned files (`src/backend/baseline/mod.rs`,
`src/bin/jx/llvm_entry.rs`, `src/bin/jx.rs`) that drifted while the first
treatment build ran — that contaminated arm was discarded and rebuilt from the
frozen tree, which reproduces the baseline binary byte-for-byte
(`sha256 89d9e42d…` on both builds). `taskset -c 10`,
`perf stat -e instructions,cycles`.

| probe | side | instructions | cycles | wall_ms | checksum |
|---|---|---|---|---|---|
| richards-5k | base | 3,770,277,575 | 1,558,953,627 | 490 | 1048807080 |
| richards-5k | treat | 3,770,877,460 | 1,598,417,676 | 486 | 1048807080 |
| richards-50k | base | 36,495,839,723 | 15,395,084,831 | 4662 | 1897599992 |
| richards-50k | treat | 36,492,574,288 | 14,925,824,873 | 4468 | 1897599992 |
| storelane | base | 6,630,076,755 | 2,170,300,507 | 669 | 620439206 |
| storelane | treat | 6,632,832,244 | 2,210,752,109 | 666 | 620439206 |
| keychurn | base | 6,493,881,062 | 2,535,110,890 | 753 | 238056000 |
| keychurn | treat | 6,494,504,644 | 2,560,766,852 | 772 | 238056000 |
| computed-store | base | 835,210,460 | 355,307,041 | 114 | 1799970000 |
| computed-store | treat | 835,142,565 | 347,589,860 | 113 | 1799970000 |
| engine-store | base | 3,480,193,626 | 1,472,021,988 | 459 | 2105152706 |
| engine-store | treat | 3,483,533,357 | 1,468,045,828 | 454 | 2105152706 |

Deltas (treat − base):

| probe | instructions | cycles | wall |
|---|---|---|---|
| richards-5k | +0.016% | +2.53% | −0.82% |
| richards-50k | −0.009% | −3.05% | −4.16% |
| storelane | +0.042% | +1.86% | −0.45% |
| keychurn | +0.010% | +1.01% | +2.52% |
| computed-store | −0.008% | −2.17% | −0.88% |
| engine-store | +0.096% | −0.27% | −1.09% |

All checksums identical between arms on every probe.

**Reading — the change is neutral on every probe, and §1 says why.** The
instruction deltas all sit inside the counters' own run-to-run variation
(±0.5%: the VM's std-`HashMap` side tables are randomly seeded per process, so
one binary re-counts ±0.5% between runs — measured directly, the baseline
binary alone counts 6,659,816,071 and 6,626,487,187 instructions on `storelane`
in two runs). The cycle deltas swing ±3% between A/B runs (richards-50k
measured +2.30% and −3.05% on two clean pairs) because the pinned core's SMT
sibling is shared with sibling agents, so cycles are not a stable metric on
this machine right now; wall is likewise mixed. The one signal that is real is
*which lane each probe exercises*: every probe's stores are served by the
site-IC probe or the register walk's own fast lane, both in read-only files
(§1). `set_prop_object`'s own-store tail — the path this change makes cheaper
— is reached ~117 times in Richards, ~0 times in the store-heavy probes (their
adds go to `shape_transition_add`, not the tail), and ~360K times in
`engine-store` (own-data stores on Class/function-shaped receivers, where both
fast lanes decline). There the removed probe is one of six on the path, so the
win is below the noise floor. The change is therefore **exact and free, not a
measured Richards win** — and §1 explains why a Richards win is not available
from `ops_objects.rs`: Richards' 7.5M SetPropConst ops are served by
`ic_own_store_core` + the `property_attrs` probe + `InlineCacheSlot::lookup`,
all in `src/vm/interpreter.rs`, `src/vm/fast_hash.rs` and `src/ic/vm_ic.rs`.

Rejected arm for the record (`treat2` = lane + landed change): storelane
instructions **+0.13%** (vs +0.042% for the landed change alone) and
computed-store instructions +0.10% (vs −0.008%), i.e. the lane converts the
landed change's flat profile into a small loss on exactly the workloads it was
meant to help.

---

## 4. Gates

`python3 reports/t262_verify/regress_gate.py --jx <bin> --kernel-timeout 240`

| binary | PASS | FAIL | pass-rate | newly-failing | kernels | verdict |
|---|---|---|---|---|---|---|
| treat (`c19e8ed9…`) | 1092 | 8 | 99.27% | **0** | 5/5 exact | **OK** |
| base (`89d9e42d…`, control) | 1092 | 8 | 99.27% | **0** | 5/5 exact | **OK** |

The two arms are byte-for-byte identical in gate outcome. The 3
"newly-passing" rows the gate prints against `regression_baseline.txt` appear
identically for **both** arms — pre-existing baseline drift, not caused by this
change.

Kernel checksums (both arms, verified directly and by the gate):
fib=832040, mandelbrot=97350000, spectral=0, fannkuch=-29539, nbody=-5902.

New tests in `tests/vm_bytecode.rs` — 11 new, **116 passed / 0 failed** in
`cargo test --test vm_bytecode` (105 pre-existing + 11 new), all driven through
the real parse→lower→VM path via `run_source`, pinning that the store lane's
semantics are EXACT through the generic path the landed change touches:
`store_lane_ordinary_own_data_write_is_exact`,
`store_lane_add_transitions_the_shape`,
`store_lane_non_writable_descriptor_keeps_generic_path`,
`store_lane_inherited_setter_still_fires`,
`store_lane_own_setter_takes_precedence_over_data`,
`store_lane_proxy_set_trap_observes_the_write`,
`store_lane_prototype_mutation_is_observed`,
`store_lane_non_extensible_receiver_rejects_add`,
`store_lane_mapped_arguments_write_reaches_the_binding`,
`store_lane_hot_loop_of_own_data_writes_is_exact`,
`store_lane_polymorphic_sites_stay_exact`.
Every expected value was first measured on the frozen baseline binary and
corrected against measured engine behaviour where my first arithmetic was
wrong (the assignment expression yields the stored value, not `Bool(true)`;
a sloppy write to a non-extensible object still yields the RHS).

A 25-case store-semantics differential (`store-semantics.js`: own data, adds,
non-writable sloppy/strict, inherited + own accessors, Proxy traps incl.
strict false-return, prototype mutation, non-extensible, freeze, mapped
arguments, array index/length/named, class + private fields, delete/re-add,
symbol keys, `__proto__`, numeric-ish keys, hot loop, polymorphic sites,
setter that reshapes, getter-only, sealed) is **byte-identical** between the
arms, as are 11 targeted probe files (md5-matched).

---

## 5. Full chunked suite (official test262, strict VM-only)

Runner: `reports/agent4-round55-compat/strict_full_campaign.py` (the same
trusted assessor and default/strict scenario split the 104,193-scenario ledger
uses), one run per arm over `/root/extraction/dataset/test262`, 2 workers, 2 s
timeout, both arms launched together so they consume identical CPU contention.
Both runs consume the identical `scenarios.jsonl` task list in the same order,
so row *N* of one file is the same `(file, scenario)` as row *N* of the other —
the diff is exact, not sampled.

## 5. Full chunked suite (official test262, strict VM-only) — COMPLETE

Runner: `reports/agent4-round55-compat/strict_full_campaign.py` (the same
trusted assessor and default/strict scenario split the 104,193-scenario ledger
uses), one run per arm over `/root/extraction/dataset/test262`, 2 workers, 2 s
timeout, both arms launched together so they consume identical CPU contention.
Both runs consumed the identical `scenarios.jsonl` task list in the same order,
so row *N* of one file is the same `(file, scenario)` as row *N* of the other —
the diff is exact, not sampled.

| metric | value |
|---|---|
| scenarios compared | **104,193 / 104,193** (both arms complete) |
| base pass total | 96,870 |
| treat pass total | **96,871** |
| pass → fail | 4 |
| fail → pass | 5 |
| other status transitions | 16 |
| **real regressions** | **0** |

All 25 transitions are in `test/built-ins/RegExp/property-escapes/` and
`test/built-ins/RegExp/CharacterClassEscapes/`, and every one is a timing
artefact of the 2 s per-scenario timeout under CPU contention (`timeout` /
`instrumented_run_disagreement`), symmetric in kind (4 pass→fail, 5 fail→pass,
16 other). Three independent checks confirm they are not an effect of this
change:

1. all **441** files in `test/built-ins/RegExp/property-escapes/generated/`
   produce byte-identical output on the two arms when run directly
   (`--tier=vm-only`, pinned core, back-to-back) — as do the 4 individual
   pass→fail files and the one non-RegExp transition
   (`encodeURI/S15.1.3.3_A2.3_T1.js`, a fail→pass);
2. the two arms' full classification profiles over all 104,193 scenarios are
   identical to within 3 rows (0.003%): `verified_vm_execution` 87,967 vs
   87,966, `frontend_parse_negative` 8,904 vs 8,904,
   `runtime_or_harness_failure` 2,405 vs 2,405, `unsupported_host_api` 539 vs
   539, `timeout` 1,000 vs 997, `unverified` 3,348 vs 3,353,
   `crash_or_infrastructure` 30 vs 29;
3. re-running the 4 flaked files **in isolation through the same assessor**
   (same 2 s timeout) flips them again — and the *baseline* arm is the worse
   one there: base 2 pass / 4 timeout / 2 unverified, treat 4 pass / 3 timeout
   / 1 unverified. A real regression cannot make the baseline arm fail more
   often than the treatment arm.

The same directory flips for the baseline binary against itself between runs —
the strcmp agent recorded the identical artefact on 2026-12-11.

**Caveat on the absolute count:** the 2 s per-scenario timeout on a machine
shared with sibling agents (up to five concurrent `rustc` builds ran through
the window) inflates the `timeout` row count (1,000 rows), so the 96,871 pass
total is not directly comparable to the controller's 101,691 / 104,193
reference, which came from a longer-timeout configuration. The **differential**
is unaffected: both arms used the identical timeout, worker count and task
list, and were launched together so they consumed identical contention — and
the treat arm met or beat the base arm on every category.

### Object / Array / Reflect directories (complete in both arms)

Extracted from the same `results.jsonl` rows, same assessor, same scenarios:

| directory | scenarios | base pass | treat pass | status diffs | pass→fail |
|---|---|---|---|---|---|
| `test/built-ins/Object` | 6,802 | 6,762 | 6,762 | **0** | **0** |
| `test/built-ins/Array` | 6,119 | 5,962 | 5,962 | **0** | **0** |
| `test/built-ins/Reflect` | 306 | 306 | 306 | **0** | **0** |
| **total** | **13,227** | **13,030** | **13,030** | **0** | **0** |

---

## 6. Ownership deviation

The A/B pair was built from a **frozen private snapshot** of the crate rather
than the live tree, and the first treatment build from the live tree was
**discarded**: `diff -rq` showed three sibling-owned files
(`src/backend/baseline/mod.rs`, `src/bin/jx/llvm_entry.rs`, `src/bin/jx.rs`)
had changed under the running build, which contaminated that arm's instruction
counts (a spurious −4.5% cycles on richards-5k that vanished on the clean
pair). The frozen tree reproduces the baseline binary byte-for-byte, so the
shipped pair differs only by `src/vm/ops_objects.rs`.