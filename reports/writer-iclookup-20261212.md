# STATUS — VM Tier-0 IC lookup cost (per-hit probe reduction)

**Date:** 2026-12-12 · **Area:** `src/ic/vm_ic.rs`, `src/vm/fast_hash.rs`,
`src/vm/interpreter.rs`
· **Verdict:** change lands, gate VERDICT OK, 0 newly-failing, kernels exact,
full suite 104,193/104,193 compared with **0 pass→fail**, Object/Array/Reflect/Proxy
dirs **diff=0**, IC-semantics differential byte-identical, unit + integration
tests **436/436**.

---

## 1. Attribution (perf record, `taskset -c 10`, `--tier=vm-only`)

Two profiles, identical methodology (12 × `bench/jx/perf_jetstream_richards.js`,
`perf record -F 1999 --call-graph=dwarf`, flat self), on a **frozen tree pair**
that differs only in the three files this change touches (§3):

| symbol | base | treat | note |
|---|---|---|---|
| `Interpreter::decoded_epoch` | 9.80% | 9.90% | dispatch loop |
| `Interpreter::ic_own_load_core` | 1.96% | 2.08% | load-lane site-IC probe (`lookup` now inlined into it) |
| `ic::vm_ic::InlineCacheSlot::lookup` | **1.26%** | — (inlined) | IC key compare |
| `Interpreter::ic_own_store_core` | 0.25% | 0.51% | store-lane probe (attrs filter now inlined into it) |
| hashbrown `get_inner::<PropertyAttrQuery>` | **0.60%** | **0.12%** | the `property_attrs` writability probe — **−80%** |
| hashbrown `Equivalent::equivalent` | 0.12% | 0.11% | |
| **IC hit-path total** | **4.19%** | **2.82%** | **−33% of its own share** |

Opcode census (`JX_VM_OPCOUNTS`) on Richards: `GetPropConst` = 8,645,193 and
`SetPropConst` = 7,510,128 per 5-iteration run. Site-IC census
(`JX_PROPERTY_IC_STATS`): `JX-SITE-IC hits=1,147,916 misses=295
hit_rate=99.9743%` — so essentially every probe is a **hit**, and the per-hit
cost *is* the probe cost. That is what §3 attacks.

**On the numbers quoted in the task.** The task cited `lookup` 3.46% +
`ic_own_load_core` 4.23% + `property_attrs get_inner` 3.60%, which come from
`reports/writer-storelane-20261212.md` (a different binary, `sha256 89d9e42d…`,
9K samples, where `decoded_epoch` measured 21.76%). Re-measured on today's tree
the same three symbols total **4.19%**, not 11.3%. Both profiles are reported
because the *direction* is identical — the IC hit path is the only place in the
VM where a hit still pays a full key re-hash and a descriptor-table probe — but
the addressable share on the current tree is ~4%, so the end-to-end win is
bounded by that.

---

## 2. A/B — frozen pair, min-of-21 interleaved, `taskset -c 10`

Both arms were built from **one frozen copy of the tree** (`/tmp/opencode/
writer-iclookup/frozen`, 65 MB) that differs only in the three owned files, so
no other agent's concurrent edit can confound the pair. (The first A/B pair was
built from the live tree and *was* confounded — another agent added a
`verify_module` call to `src/vm/interpreter.rs` mid-session; those numbers are
retired and are not reported as results.)

| workload | instructions | cycles | wall |
|---|---|---|---|
| richards-5k | **−0.419%** (min) / −0.521% (med) | −0.211% / −0.256% | +0.882% / −1.333% |
| richards-50k | **−0.631%** (min) / −0.626% (med) | −1.078% / −0.275% | −1.892% / −0.595% |

Property probes (min-of-11 interleaved) — these isolate the IC path, so they
show the change at full strength:

| workload | instructions | cycles |
|---|---|---|
| `perf_register_own_get` | **−1.007%** | **−8.315%** (min) / −9.021% (med) |
| `perf_register_own_set` | **−1.859%** | **−8.807%** / −9.105% |
| `perf_prop_miss_hot` | −0.223% | −4.161% / −5.035% |
| `perf_prop_miss_long` | −0.234% | −4.113% / −3.482% |
| `perf_prop_inherited_hot` | +0.265% | −4.142% / −2.528% |

Instruction counts are the low-variance metric here (run-to-run spread on the
*same* binary is ±0.4% instructions but ±7% cycles, because other agents'
`rustc` builds share the machine); every workload except the inherited-read
probe is down on instructions, and all five are down on cycles. The one
instruction regression (`perf_prop_inherited_hot`, +0.265%) is the cost of the
new `shape_id == 0` early exit on a workload whose IC probes all *miss* — and
it is repaid 15× on cycles, because the miss path also drops from two compares
per way (`filter(is_used)` + shape) to one.

---

## 3. Changes

### `src/ic/vm_ic.rs`

1. **`key_fingerprint` replaces the byte-serial FNV-1a fold in the hot probe.**
   The old fold spent one *serially-dependent* multiply per key byte — nine for
   `scheduler`. The new one is:
   * **exact for 1..=4 byte keys** — the key's own little-endian word, read with
     fixed-width loads, so within a length it is injective. The short names that
     dominate property traffic (`id`, `key`, `val`, `name`, `beta`) therefore
     compare *exactly*, not probabilistically — strictly stronger than the fold
     it replaces. (Cross-length pairs such as `b"a"`/`b"a\0"` do share a word,
     but `key_matches` compares the length first, so they never reach it.)
   * **4 bytes per dependent multiply for longer keys** — a 9-byte name costs
     three multiplies instead of nine.
   * **memcpy-free on every path.** A variable-length tail copy lowers to a
     `memcpy` call; the first version of this change used one and measured
     *worse* than the FNV loop it replaced (+1.56% instructions on
     `perf_register_own_get`). The tail is now walked as a plain byte slice.
   `fnv1a_32` is retained unchanged (still `pub`, still tested) so nothing
   outside this module can break.
2. **`key_matches` takes `&[u8]`**, so the caller hashes the key once per access
   rather than re-deriving `as_bytes()` per way.
3. **`lookup` is a direct-mapped probe.** An early `shape_id == 0` exit (no live
   object carries shape id 0, so a 0 query could only match a free way — exactly
   what the old `filter(is_used)` pass guaranteed), then way 0 is compared with
   no loop — where a monomorphic site's only entry always lives — then the same
   set-associative scan over `ways[1..]`, with `is_used` folded into the shape
   compare instead of costing a branch per way.

### `src/vm/fast_hash.rs`

4. **`PropertyAttrsTable`** — a newtype over the descriptor map plus a
   write-on-insert `with_attrs: FxHashSet<usize>` admission set. It exposes the
   same surface the ~320 existing call sites use (`insert`, `get`, `remove`,
   `contains_key`, `keys`, `iter`, `entry`, `Default`, `IntoIterator`), so no
   file outside the three owned ones needed an edit. The set is never pruned: a
   stale index (object died, last entry removed) can only send a reader back to
   the full probe, which answers exactly what it always did — so the filter is
   exact in both directions and needs no epoch, refcount or GC hook. The heap's
   per-object remap re-inserts every surviving entry through `insert`, so the
   set is rebuilt for free.

### `src/vm/interpreter.rs`

5. `property_attrs` field type → `PropertyAttrsTable`.
6. **The store IC's writability probe is folded behind the admission bit:**
   `&& (!self.property_attrs.object_has_attrs(o.0) || …get(attr_key(o.0, key))…)`.
   A clear bit means no descriptor entry exists for that object at all, so the
   probe it replaces could only ever have answered "writable".

---

## 4. Why the semantics are unchanged

* **`lookup`.** `learn` refreshes a matching `(heap owner, shape)` *in place*
  rather than adding a second way for it, so at most one way can ever match a
  given query — the probe order cannot change *which* entry is found, only how
  soon. The `shape_id == 0` early exit is precisely the invariant the old
  `filter(is_used)` enforced. `key_matches` still compares `heap_owner`,
  `key_len` and a 32-bit fingerprint of the key bytes: the same
  defence-in-depth class as before (INVARIANT 5 — a cache entry, never a
  certificate), and *stronger* for the short keys that dominate traffic.
* **`key_fingerprint`.** Same 32-bit output, same comparison site, same
  `key_len` pre-filter. Nothing about the state machine, the admission rules,
  the miss path or the entry layout changes: `OwnDataSiteEntry` is still 24
  bytes and `InlineCacheSlot` still 104 (both size assertions still pass).
* **`PropertyAttrsTable`.** `object_has_attrs(idx) == false` implies the map has
  no entry for `idx`, so `get(attr_key(idx, k))` is `None` and the old
  `is_none_or(|a| a.0)` is `true`. `object_has_attrs(idx) == true` falls through
  to the unchanged probe. The wrapper adds no behaviour of its own.
* Mono / poly / megamorphic transitions, negative own-misses, shape
  transitions, prototype invalidation, GC, and the buffer/arguments/array/Proxy
  exclusions are all untouched.

---

## 5. Gates

`python3 reports/t262_verify/regress_gate.py --jx <bin> --kernel-timeout 240`

| binary | PASS | FAIL | pass-rate | newly-failing | kernels | verdict |
|---|---|---|---|---|---|---|
| treat (`fb3e9300…`, frozen pair) | 1092 | 8 | 99.27% | **0** | 5/5 exact | **OK** |

Kernel checksums (verified directly and by the gate):
`fib=832040, mandelbrot=97350000, spectral=0, fannkuch=-29539, nbody=-5902`.

**Full chunked suite** — `reports/agent4-round55-compat/strict_full_campaign.py`
over `/root/extraction/dataset/test262`, one run per arm, 2 workers, 2 s
timeout, identical `scenarios.jsonl` task list in the same order:

| metric | value |
|---|---|
| scenarios compared | **104,193 / 104,193** (both arms complete) |
| base pass total | 96,868 |
| treat pass total | **96,879** |
| **pass → fail** | **0** |
| fail → pass | 11 |
| other status transitions | 9 |
| **real regressions** | **0** |

All 20 transitions are timing artefacts of the 2 s per-scenario timeout under
CPU contention, and every one is in `test/built-ins/RegExp/property-escapes/
generated/`, `test/language/identifiers/start-unicode-13.0.0-*` or
`test/staging/sm/RegExp/unicode-braced.js`: 11 `fail→pass` are
`A=timeout → B=verified_vm_execution`, and the 9 others are
`timeout ↔ instrumented_run_disagreement` flips inside the same RegExp
directory. None touches Object, Array, Reflect, Proxy, or any property-access
path. The classification profiles are identical to within 15 rows out of
104,193 (0.014%): `verified_vm_execution` 87,964 vs 87,975, `timeout` 1,010 vs
995, `unverified` 3,343 vs 3,342, `frontend_parse_negative` 8,904 vs 8,904,
`runtime_or_harness_failure` 2,405 vs 2,405, `unsupported_host_api` 539 vs 539,
`crash_or_infrastructure` 28 vs 33.

On the absolute count: 96,879/104,193 = **92.98%**, which is *above* the
canonical `reports/t262_verify/STRICT_BASELINE.md` ledger figure of 95,225
(91.39%). The ~101,683 figure in the task brief corresponds to a
near-zero-timeout run; this run carried 995 timeouts because it shared the
machine with other agents' `rustc` builds (load average 2.2–4.9 throughout).
The gate that matters — **0 pass→fail** — holds exactly.

**Object / Array / Reflect / Proxy directory differential** — every `.js` under
`test262/test/built-ins/{Object,Array,Reflect,Proxy}` run through both arms with
`--tier=vm-only`, stdout+stderr+exit status concatenated and diffed:

| directory | files | result |
|---|---|---|
| Object | 3,411 | **diff=0** |
| Array | 3,083 | **diff=0** |
| Reflect | 153 | **diff=0** |
| Proxy | 311 | **diff=0** |
| **total** | **6,958** | **diff=0** |

**IC-semantics differential** — a 15-scenario / 45-output-line probe
(`/tmp/opencode/writer-iclookup/ic-semantics.js`) covering monomorphic
load+store, polymorphic→megamorphic (4 shapes then a 5th and 6th), negative
own-miss with prototype/getter answers, shape transition at a live site,
prototype mutation to a data value and then to an accessor, non-writable
descriptors (sloppy and strict), own accessors, long keys past every inline
buffer, 1..6-byte keys (the exact-fingerprint window), GC churn with object
reuse, computed keys at one PC, arrays / mapped arguments / `ArrayBuffer` /
`Float64Array` / `Proxy` receivers, symbol and numeric-ish keys, delete/re-add,
and sealed/frozen receivers: **byte-identical between the arms** on both the
live pair and the frozen pair.

**Unit / integration tests**

| target | result |
|---|---|
| `cargo test --lib ic::` | **270 passed / 0 failed** (incl. 6 new) |
| `cargo test --lib vm::fast_hash` | **3 passed / 0 failed** (2 new) |
| `cargo test --test vm_ic` | 12 / 12 |
| `cargo test --test vm_ic_sites` | 12 / 12 |
| `cargo test --test vm_bytecode` | **139 / 139** |
| **total** | **436 / 436** |

One `vm_bytecode` test, `call_method_const_only_for_plain_literal_keys`
(`o.m(...[])` lowering to `CallThisSpread` rather than `CallMethodSpread`),
failed during this work. It was **proven pre-existing and unrelated**: reverting
all three owned files to their frozen-baseline content and rebuilding reproduced
the identical panic at `tests/vm_bytecode.rs:1201`. It lives in `src/lower/`,
which this change does not touch, and a concurrent agent has since fixed it —
the final run above is 139/139.

---

## 6. Deliberately not done

* **Flattening `ic_sites: Vec<Option<Box<FunctionIc>>>` → `Vec<FunctionIc>`**
  would remove one dependent load per access, but `FunctionIc` is 96 bytes
  against an 8-byte `Option<Box>`, and the side table is sized by the largest
  `fid` a module has executed — a 12× memory increase on a per-module table for
  an estimated ~0.1%. Not worth it under the RAM gate.
* **A per-slot "last hit way" hint** needs `&mut self` in `lookup` plus a store
  on every hit, and buys nothing for the dominant monomorphic case (way 0
  already hits first with no loop).

---

## 7. Artifacts

Frozen pair (identical tree, three owned files differ):
`/tmp/opencode/writer-iclookup/jx-base2` (`7b99f70c…`) and
`/tmp/opencode/writer-iclookup/jx-treat2` (`fb3e9300…`); frozen tree at
`/tmp/opencode/writer-iclookup/frozen`. Suite results at
`suite-base/results.jsonl` and `suite-treat/results.jsonl`; profiles at
`perf-base2.data` / `perf-treat2.data`.