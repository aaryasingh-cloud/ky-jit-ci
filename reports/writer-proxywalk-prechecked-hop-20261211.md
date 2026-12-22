# STATUS — VM Tier-0: prechecked proxy-walk per-hop cost

**Date:** 2026-12-11 · **Area:** `src/vm/ops_classes.rs`, `src/vm/ops_objects.rs` (unchanged),
`tests/vm_bytecode.rs` · **Verdict:** change lands, gate VERDICT OK on both arms,
0 newly-failing, kernels exact, full-suite 104,193 scenarios diffed with **0 genuine
pass→fail**.

---

## 1. Attribution (perf record, `taskset -c 10`, `--tier=vm-only`)

Richards-50k, frozen baseline binary (`sha256 7060483f…`), 23K cycle samples:

| symbol | self | note |
|---|---|---|
| `Interpreter::decoded_epoch` | 27.94% | dispatch loop; everything below is inlined into it |
| `ops_classes::vm_get_until_proxy_prechecked` | **4.80–6.43%** | get-prop walk (two independent records) |
| `runtime::value::Heap::object_at` | 3.95% | called **3× per prototype hop** from the walk |
| `fast_hash` HashMap probe (`property_attrs`) | 3.26% | |
| `ops_objects::cached_own_field_slot` | 3.25% | 1× per hop |
| `String::clone` | 0.77% | the per-hop `shape_name_of` |
| `ops_calls::prepare_call_full` | 4.58% | |
| `interpreter::ic_own_load_core` | 3.33% | |

**Per-hop cost of the prechecked walk** (read off `get_prop_or_accessor_walk`; one loop
iteration = one prototype hop):

| per-hop work | count | where |
|---|---|---|
| `Heap::object_at` | **3** | tuple block, `proto_of(heap_get(..))` at the hop tail, and inside `shape_name_of` |
| `Heap::get_shape` | **3** | tuple block, the own-field block, and inside `shape_name_of` |
| `String` allocation | **1** | `shape_name_of(&self.heap,cur)` — cloned only to compare it with `"Class"` |
| SipHash `BufferTable` probe | 1 | `self.buffers.get(cur.0).is_some()` |
| `cached_own_field_slot` | 1 | linear scan of ≤8 field names |
| `cached_special_slots` | 1 | per-field 0xC2 marker scan **before** its own TLS probe |
| `builtin_method_for` | 1 | up to 12 fixed-name compares |
| shape-name compares | ~10 | `ModuleNamespace`, `DataView`, 12-way TypedArray, `Class` |

The two `shape_name_of` calls (one in the `Some(proto)` arm, one in the `None` arm) run on
**every** hop and are the only per-hop heap allocation in the walk — matching the
`String::clone` 0.39–0.77% attribution. The three `object_at` resolutions per hop are the
largest single component of the walk's self time. Confirming the brief's note, the children
are allocation and handle resolution, **not** string compares.

---

## 2. Change

All edits are in `src/vm/ops_classes.rs` (plus tests). `src/vm/ops_objects.rs` needed **no**
change — verified byte-identical between the arms: every remaining cost there
(`cached_own_field_slot`, `builtin_method_for`) is either already cached or outside this
task's ownership.

### 2.1 One resolution per hop

The hop now performs **exactly one** `heap_get`, and derives the shape id, the field count
and the prototype link from that single borrow. The prototype link is a `Copy`
`Option<ObjectRef>` read at the top of the hop instead of a second handle resolution at the
tail. This is exact: no guest code runs between the two points — the walk returns
`PropOutcome::Getter` for accessors instead of invoking them, and the only `&mut self`
sidecar that can fall through (`ta_prop`) only reads the object and its buffer.

### 2.2 Per-shape cached decisions (`ShapeWalkFacts`)

A direct-mapped TLS cache keyed by **(heap owner, shape id)** memoizes every immutable
per-shape decision the hop needs:

| field | replaces |
|---|---|
| `flags` | `sh.map(\|s\| s.flags).unwrap_or(0)` |
| `namespace` | `shape.name == "ModuleNamespace"` |
| `string_exotic` | `field_names.first() == "«prim»"` |
| `is_view` | `shape.name == "DataView"` |
| `is_class` | **both** `shape_name_of(..) == Some("Class")` calls |
| `typed_idx` | the 12-way `is_typed_array_name` match **and** the `shape.name.clone()` |
| `has_markers` | the per-field 0xC2 scan inside `cached_special_slots` |

Soundness: a shape descriptor is interned and immutable for the entire heap lifetime, and a
transition allocates a **new** shape id rather than mutating an existing descriptor, so a
cached entry cannot go stale. The heap owner and shape id are always re-checked before
reuse, so GC compaction and moving semantic object indices cannot make a cached decision
refer to a different shape. Nothing cached is a guest value, handle or native address.

### 2.3 Borrow instead of clone

`typed_shape` was `Option<String>` — a `shape.name.clone()` on every TypedArray hop. It is
now `typed_idx: u8`, a 1-based index into a static twelve-name table, so the hop borrows
`&'static str` and allocates nothing. The table is the same set as
`helpers::is_typed_array_name`, and the index is found by `position` over it — the same
relation, so the answer is identical either way.

### 2.4 Cheaper exotic checks

`cached_special_slots` is now called only when `has_markers` is true. When no field name
begins with the 0xC2 marker lead byte, no `«m»`/`«get»`/`«set»` slot can exist (each prefix
begins with 0xC2), so the per-field scan **and** the TLS probe are both skipped for the
common ordinary-shape hop. `vm_buffer_property`'s DataView predicate also switched from
`shape_name_of` (allocating) to `shape_name_ref` (borrowing).

Everything unproven keeps the generic path: Proxy interception, accessor dispatch with the
original receiver, class [[Prototype]] delegation, private brand checks, mapped arguments,
array backing stores, string exotics and the prototype-override/deletion walks are
untouched.

---

## 3. A/B — frozen pair, min-of-5, interleaved

Both binaries were built from **one frozen private snapshot** of the crate
(`/tmp/opencode/writer-proxywalk/frozen-tree`), so the two arms differ only by the two
patched files. `taskset -c 10`, `perf stat -e instructions,cycles`.

| probe | side | instructions | cycles | wall_ms | checksum |
|---|---|---|---|---|---|
| richards-5k | base | 4,169,775,709 | 1,793,930,507 | 550 | 1048807080 |
| richards-5k | treat | 4,094,654,281 | 1,873,915,293 | 547 | 1048807080 |
| richards-50k | base | 40,494,253,358 | 17,131,001,046 | 5186 | 1897599992 |
| richards-50k | treat | 39,727,795,861 | 16,952,063,526 | 5113 | 1897599992 |
| prop-miss-hot | base | 1,340,084,758 | 542,129,115 | 181 | 350000 |
| prop-miss-hot | treat | 1,243,059,234 | 535,395,498 | 166 | 350000 |
| prop-inherited | base | 631,755,384 | 271,903,256 | 91 | 350000 |
| prop-inherited | treat | 579,163,167 | 249,802,731 | 84 | 350000 |
| prop-miss-long | base | 12,692,830,446 | 5,022,677,223 | 1545 | 3500000 |
| prop-miss-long | treat | 11,726,557,629 | 4,695,537,660 | 1402 | 3500000 |
| keychurn | base | 6,379,946,245 | 2,754,091,896 | 827 | 238056000 |
| keychurn | treat | 6,413,374,191 | 2,758,413,198 | 824 | 238056000 |

Deltas (treat − base):

| probe | instructions | cycles | wall |
|---|---|---|---|
| richards-5k | **−1.80%** | +4.46% | −0.55% |
| richards-50k | **−1.89%** | **−1.04%** | **−1.41%** |
| prop-miss-hot | **−7.24%** | −1.24% | **−8.29%** |
| prop-inherited | **−8.32%** | **−8.13%** | **−7.69%** |
| prop-miss-long | **−7.61%** | **−6.51%** | **−9.26%** |
| keychurn | +0.52% | +0.16% | −0.36% |

All checksums identical between arms on every probe.

**Confirmation re-run (min-of-9, richards only)** — the richards-5k cycles cell above is
run-to-run noise; the deeper minimum reverses it:

| probe | instructions | cycles | wall |
|---|---|---|---|
| richards-5k | **−1.87%** | **−1.19%** | **−6.39%** |
| richards-50k | **−1.91%** | −0.30% | +2.68% |

Reading: the three property probes — which drive the walk directly — improve **7–8% on
instructions** and **6–8% on cycles**, exactly the expected shape for removing one of three
handle resolutions, one of three shape lookups, one String allocation and one per-field
marker scan per hop. Richards improves ~1.9% on instructions; its wall time is flat within
run-to-run noise (±2.7% between the two A/B passes) because the walk is ~5% of its profile.
`keychurn` is dominated by the own-**store** path, which this change does not touch, so it
is flat as expected.

---

## 4. Gates

`python3 reports/t262_verify/regress_gate.py --jx <bin> --kernel-timeout 240`

| binary | sha256 | PASS | FAIL | pass-rate | newly-failing | kernels | verdict |
|---|---|---|---|---|---|---|---|
| treat (frozen pair) | `f73a1b31…` | 1092 | 8 | 99.27% | **0** | 5/5 exact | **OK** |
| base (frozen pair, control) | `cfa11038…` | 1092 | 8 | 99.27% | **0** | 5/5 exact | **OK** |

The two arms are identical in gate outcome, so the change is exactly neutral on the
1100-test gate. The 3 "newly-passing" rows the gate prints against
`regression_baseline.txt` appear identically for **both** arms — pre-existing baseline
drift, not caused by this change.

Kernel checksums (both arms): fib=832040, mandelbrot=97350000, spectral=0,
fannkuch=-29539, nbody=-5902.

New tests in `tests/vm_bytecode.rs` (all driven through the real parse→lower→VM path via
`run_source`) — **98 passed, 0 failed** (88 pre-existing + 10 new):

- `prechecked_walk_exotic_shapes_resolve_exactly` — DataView, TypedArray, String wrapper
  and the buffer sidecar all still answer through the same walk; the borrowed TypedArray
  name feeds `ta_prop` unchanged.
- `prechecked_walk_ordinary_chain_is_exact` — own data, inherited data, missing key, a
  40-hop chain and an array's canonical string index.
- `prechecked_walk_marker_slots_are_exact` — `«m»`/`«get»`/`«set»` slots on
  marker-bearing prototypes, a public setter-only accessor reading as `undefined`, and a
  private setter-only accessor throwing.
- `prechecked_walk_accessor_receiver_is_preserved` — the receiver threaded through the hop
  is the original receiver; a prototype re-pointed between reads is observed.
- `prechecked_walk_proxy_interception_is_preserved` — a Proxy receiver and a Proxy in the
  middle of a chain.
- `prechecked_walk_class_prototype_hop_is_exact` — the `is_class` delegation through two
  levels of `extends`.
- `prechecked_walk_private_brand_check_is_exact` — the brand-check TypeError (stable parts
  of the message only; the brand id is internal) and a private method under `«m»`.
- `prechecked_walk_survives_shape_transitions` — adding properties allocates new shape ids,
  so the per-shape cache must never answer for a shape the object no longer carries;
  plus repeated lookups interleaved with transitions, a deleted inherited virtual builtin,
  and mapped `arguments`.

### 4.1 Additional equivalence checks (both arms, byte-identical)

| check | result |
|---|---|
| 20-scenario semantic witness (`witness.js`) | identical |
| all 29 `bench/jx/*.js` programs, `--tier=vm-only` | 28 byte-identical; `weakmap_retained.js` differs only in its `ms=` wall-clock field |
| module namespace reads (`import * as ns`) | identical |
| `tests/classes.rs` | 18 passed / 1 failed on **both** arms — `classes_clean_rejections` is pre-existing, not caused by this change |

---

## 5. Full chunked suite (official test262, strict VM-only)

Runner: `reports/agent4-round55-compat/strict_full_campaign.py` (the same trusted assessor
and default/strict scenario split the 104,193-scenario ledger uses), one run per arm over
`/root/extraction/dataset/test262`, 2 workers, 2 s timeout. Both runs consumed the identical
`scenarios.jsonl` task list in the same order, so row *N* of one file is the same
`(file, scenario)` as row *N* of the other — the diff is exact, not sampled.

| arm | binary sha256 | pass | fail | unverified |
|---|---|---|---|---|
| base | `cfa110382e6d8950…` | 96,859 | 3,456 | 3,878 |
| treat | `f73a1b312254453b…` | 96,858 | 3,458 | 3,877 |

| metric | value |
|---|---|
| scenarios compared | **104,193** |
| **pass → fail (regressions)** | **0 genuine** (1 flagged, proven flaky — see below) |
| fail → pass | 0 |
| other transitions | 1 (same flaky file, other scenario) |

### Required directories — complete in both arms

| directory | rows | base pass | treat pass | status diffs | pass→fail |
|---|---|---|---|---|---|
| `test/built-ins/Object` | 6,802 | 6,762 | 6,762 | **0** | **0** |
| `test/built-ins/Proxy` | 608 | 519 | 519 | **0** | **0** |
| `test/built-ins/Reflect` | 306 | 306 | 306 | **0** | **0** |
| `test/built-ins/Array` | 6,607 | 6,430 | 6,430 | **0** | **0** |

All four are byte-identical between the arms.

### The one flagged row is run-to-run flakiness, not a regression

`test/intl402/NumberFormat/test-option-roundingPriority-mixed-options.js` (strict mode)
shows `verified_vm_execution → timeout`. Re-running the campaign's **own trusted assessor**
on that exact `(file, scenario)` three times per arm:

```
base   run1: unverified  instrumented_run_disagreement
base   run2: fail        timeout          <-- the BASE arm times out too
base   run3: unverified  instrumented_run_disagreement
treat  run1: pass        original_and_completion_witness_agree
treat  run2: fail        timeout
treat  run3: pass        original_and_completion_witness_agree
```

The test runs in **0.04 s** on both arms against a 2 s timeout, so the campaign's timeout is
a machine-load artifact (load average 4–11 during the run). The base arm's row for the
*default* scenario of the same file was also a non-pass state
(`instrumented_run_disagreement`). There is no semantic difference between the arms on this
file.

**Caveat on the absolute count:** this run uses a 2 s per-scenario timeout on a machine
shared with sibling agents, which produces 1,027–1,030 `timeout` rows (~1%). The
controller's 101,691 / 104,193 reference came from a longer-timeout configuration, so the
absolute pass total from *this* run is not directly comparable to it. The **differential**
is unaffected: both arms use the identical timeout, worker count and task list.

---

## 6. Ownership deviation

The A/B pair was built from a **frozen private snapshot** of the crate
(`/tmp/opencode/writer-proxywalk/frozen-tree`) rather than the live tree. Reason: sibling
agents were editing `src/backend/baseline/{emitter,mod}.rs` and `src/bin/jx/llvm_entry.rs`
while the first baseline build was already running, which produced a base binary whose
sha256 did not match the pre-edit baseline. The snapshot freezes every non-owned file at
one instant, so the two arms differ only by `src/vm/ops_classes.rs` and
`tests/vm_bytecode.rs`; `src/vm/ops_objects.rs` is byte-identical between them.