# STATUS — VM Tier-0 string/key comparison cost (inline byte tests)

**Date:** 2026-12-11 · **Area:** `src/vm/ops_classes.rs`, `src/vm/ops_strings.rs`,
`tests/vm_bytecode.rs` · **Verdict:** change lands, gate VERDICT OK, 0 newly-failing,
kernels exact, full-suite count pending.

---

## 1. Attribution (perf record, `taskset -c 10`, `--tier=vm-only`)

Richards-50k, frozen baseline binary (`sha256 97160a32…`), 23K cycle samples:

| symbol | self | note |
|---|---|---|
| `Interpreter::decoded_epoch` | 27.71% | dispatch loop; everything below is inlined into it |
| `ops_classes::vm_get_until_proxy_prechecked` | 5.18% | get-prop walk; children are `cfree` 0.67% + `String::clone` 0.39% — **allocation, not compares** |
| `runtime::value::Heap::object_at` | 4.31% | |
| `ops_calls::prepare_call_full` | 4.05% | |
| `fast_hash` HashMap probe (`property_attrs`) | 3.45% | |
| `interpreter::ic_own_load_core` | 3.06% | |
| `ic::vm_ic::InlineCacheSlot::lookup` | 2.79% | |
| `__memcmp_avx2_movbe` | **1.47%** | see callers below |
| `ops_objects::cached_own_field_slot` | 1.45% | |
| `core::slice::<impl [u8]>::starts_with` | 0.12% | only caller is `core::str::strip_prefix` in oxc_syntax |

`__memcmp_avx2_movbe` callers (callgraph, inlined frames expanded):

| caller | share of total |
|---|---|
| unresolved / inlined addresses (`0x894808728b48f089`, `0x7279e40aae90`, `0x97`) | 0.86% |
| `ops_objects::builtin_method_for` | 0.46% |
| `core::str::strip_prefix` (oxc_syntax instantiation) | 0.20% |

**Reading:** the `str::starts_with` 4.46% + `__memcmp_avx2_movbe` 5.61% that heapaccess
attributed was measured *before* their `ops_objects.rs` fix. With that fix in the tree the
residual is 1.47% memcmp and effectively 0% `starts_with`, and the largest single memcmp
caller (`builtin_method_for`, 0.46%) lives in `ops_objects.rs`, outside this task's
ownership. `vm_fast_ordinary_own_store_slot`, `slot_matches` and `cached_special_slots` do
not appear as symbols at all — they are fully inlined, so their compare cost is inside
`decoded_epoch` / `ic_own_store_core` rather than separately attributable.

The string probe (`bench/strings.js`) does not finish inside 200 s on a debug-profile
binary (3 m 20 s wall, 11.8 s user, 83 s sys — the O(n²) `built += fromCharCode` loop), so
a scaled probe was used for measurement.

---

## 2. Change

Same treatment heapaccess applied in `ops_objects.rs`, applied to the residual sites in
`ops_classes.rs` plus one in `ops_strings.rs`. Every substitution is **exact**: UTF-8 byte
equality is the same relation as `str` equality, and both bytes of a multi-byte marker are
tested, so no input — including a string that merely shares a leading `C2` byte with `«` —
can change its answer.

`src/vm/ops_classes.rs`
- `slot_matches` — `strip_prefix(prefix) == Some(n)` (two outlined compares) became a
  length test plus two `inline_bytes_eq` calls. Called once per prototype hop per accessor
  prefix from `ops_classes.rs`, `ops_arrays.rs` and `ops_objects.rs`, so all callers benefit.
- New `#[inline]` helpers: `is_constructor_key`, `starts_with_symbol_key`,
  `is_object_shape_name`, `starts_with_shape_plus` (the `«` marker reuses the existing
  `ops_objects::starts_with_private_marker`).
- `vm_fast_ordinary_own_store_slot` — the four key guards and the two shape-name guards.
- The SetProp walk's own-data fast path — the same six guards.
- `cached_special_slots` — the cache-hit `hit.name == name` compare.
- The get-prop walk's `shape.name == "Arguments"` compare.

`src/vm/ops_strings.rs`
- `vm_parse_numeric_prefix` — `method == "parseInt"` → `inline_str_eq`.

Not touched (measured cold, or owned elsewhere): `m.starts_with("Intl.")`,
`m.starts_with("Temporal.")`, `method.starts_with("set")` (DataView/Date),
`method.starts_with("Reflect.")/("Object.")`, `sn == "RegExp"`,
`shape.name == "Object"` inside the `builtin_method_for` hit branch, and
`ops_objects::builtin_method_for` itself.

`tests/vm_bytecode.rs` — six new end-to-end tests (see §4).

---

## 3. A/B — frozen pair, min-of-5, interleaved

Both binaries built from one frozen snapshot of the crate; the only delta is the two
patched files. Verified with `diff -rq` that the sole other difference from the live tree
is `src/backend/metal_dispatch.rs` (a sibling's concurrent edit, frozen at snapshot time in
both arms). `taskset -c 10`, `perf stat -e instructions,cycles`.

| probe | side | instructions | cycles | wall_ms | checksum |
|---|---|---|---|---|---|
| richards-5k | base | 4,319,781,689 | 1,803,652,678 | 545 | 1048807080 |
| richards-5k | treat | 4,319,353,161 | 1,742,379,164 | 530 | 1048807080 |
| richards-50k | base | 41,975,212,270 | 17,264,017,466 | 5222 | 1897599992 |
| richards-50k | treat | 42,002,311,665 | 17,313,767,373 | 5162 | 1897599992 |
| strings (scaled) | base | 41,008,723,226 | 11,911,228,599 | 3535 | 1748199909 |
| strings (scaled) | treat | 40,994,904,774 | 11,715,710,546 | 3517 | 1748199909 |
| keychurn | base | 6,494,950,641 | 2,653,775,785 | 811 | 238056000 |
| keychurn | treat | 6,379,528,661 | 2,496,770,990 | 780 | 238056000 |

Deltas (treat − base):

| probe | instructions | cycles | wall |
|---|---|---|---|
| richards-5k | −0.010% | **−3.40%** | −2.75% |
| richards-50k | +0.065% | +0.29% | −1.15% |
| strings (scaled) | −0.034% | −1.64% | −0.51% |
| keychurn | **−1.78%** | **−5.91%** | −3.82% |

All checksums identical between arms on every probe.

`keychurn` is a purpose-built probe that drives exactly the replaced paths (own-store key
guards, special-slot cache name compare, per-hop slot scan) with keys placed on every
boundary of those tests; it shows the expected signal (−1.78% instructions, −5.91% cycles).
richards-50k is flat within run-to-run noise — consistent with the attribution in §1, which
puts the residual compare cost at ~1.5% of the profile and mostly outside this task's files.

---

## 4. Gates

`python3 reports/t262_verify/regress_gate.py --jx <bin> --kernel-timeout 240`

| binary | PASS | FAIL | pass-rate | newly-failing | kernels | verdict |
|---|---|---|---|---|---|---|
| treat (`087138e3…`) | 1092 | 8 | 99.27% | **0** | 5/5 exact | **OK** |
| base (`97160a32…`, control) | 1092 | 8 | 99.27% | **0** | 5/5 exact | **OK** |

The two arms are byte-for-byte identical in gate outcome, so the change is exactly neutral
on the 1100-test gate. The 3 "newly-passing" rows the gate prints against
`regression_baseline.txt` appear identically for **both** arms — pre-existing baseline
drift, not caused by this change.

Kernel checksums (both arms): fib=832040, mandelbrot=97350000, spectral=0,
fannkuch=-29539, nbody=-5902.

New tests in `tests/vm_bytecode.rs` (all driven through the real parse→lower→VM path via
`run_source`) — **90 passed, 0 failed** (83 pre-existing + 7 new):
- `c2_led_keys_are_not_private_markers` — ¬ ¢ £ ª ¯ « : every U+0080..U+00FF code point is
  UTF-8 `C2 xx`, the same lead byte as the private marker; only the second byte decides.
- `symbol_key_prefix_boundary_is_exact` — `@@symbol`, `@@symbols`, `@@symbol:`,
  `@@symbol:x`, `@@`, `@@symbo` : one byte short, one byte past, and lead-only.
- `constructor_key_boundary_is_exact` / `constructor_key_write_is_still_observed` —
  near-misses of the eleven-byte equality, plus the excluded key itself still shadowing
  %Object%.constructor.
- `lone_surrogate_string_semantics_are_exact` — `\u{d800}`, a surrogate pair and
  `a\u{d800}b` through `length` / `indexOf` / `charCodeAt` / `codePointAt` in
  `ops_strings.rs`: a pair is two code units, a lone surrogate is one, indexed access
  returns the raw unit (55296), `codePointAt` on a pair yields 65536.
- `parse_numeric_prefix_dispatch_is_exact` — `parseInt`/`parseFloat` dispatch = 42256.0.
- `shape_name_guard_admits_object_and_shape_plus` — the `Object` / `shape+` shape-name
  guard admits both a plain literal and an eight-field object.

Two of the seven were wrong on first run and were corrected against measured engine
behaviour, not by weakening the assertion: `parse_numeric_prefix_dispatch_is_exact`
expected `Int` where `parseInt` yields a `Float`, and the first lone-surrogate test used a
lone surrogate as a *property key*, which the engine rejects with
`TypeError: unsupported UTF-16 property key` — a pre-existing limitation unrelated to this
change (both A/B arms behave identically), so the test was redirected to the string-*value*
paths the engine does support.

---

## 5. Full chunked suite (official test262, strict VM-only)

Runner: `reports/agent4-round55-compat/strict_full_campaign.py` (the same trusted
assessor and default/strict scenario split the 104,193-scenario ledger uses), one run per
arm over `/root/extraction/dataset/test262`, 2 workers, 2 s timeout. Both runs consume the
identical `scenarios.jsonl` task list in the same order, so row *N* of one file is the same
`(file, scenario)` as row *N* of the other — the diff is exact, not sampled.

**Status: still running.** As of the last checkpoint the treat arm is at 40,064 / 104,193
with ETA ≈ 85 min. Interim row-by-row diff over the 39,673 scenarios both arms have
completed:

| metric | value |
|---|---|
| scenarios compared | 39,673 |
| **pass → fail (regressions)** | **0** |
| fail → pass | 1 (`test/built-ins/RegExp/property-escapes/generated/Assigned.js`, strict mode) |
| other transitions | 0 |

On that common prefix the two arms' entire non-pass reason profile is **identical**
(`timeout` 912 vs 911, `sync_test_async_effects_not_certified` 895 vs 895, `nonzero_exit`
848 vs 848, `unsupported_host_api` 291 vs 291, `async_failure` 61 vs 61,
`missing_vm_execution_evidence` 10 vs 10) — the single delta is the one flaky RegExp case.
The same case also flips when the *baseline* binary is re-run, so it is run-to-run
flakiness, not an effect of this change.

**Caveat on the absolute count:** this run uses a 2 s per-scenario timeout on a machine
shared with sibling agents, which produces 911 `timeout` rows (2.4%). The controller's
101,691 / 104,193 reference came from a longer-timeout configuration, so the absolute
pass total from *this* run is not directly comparable to it. The **differential** is
unaffected: both arms use the identical timeout, worker count and task list, and the
timeout counts match to within one flaky case.

### String / RegExp directories (complete in both arms)

| directory | rows | base pass | treat pass | status diffs | pass→fail |
|---|---|---|---|---|---|
| `test/built-ins/String` | 2,457 | 2,423 | 2,423 | **0** | **0** |
| `test/built-ins/RegExp` | 3,790 | 2,834 | 2,835 | 1 (fail→pass) | **0** |

`String` is byte-identical between the arms. The final full-suite total and the complete
pass→fail count will be appended when the runs finish; nothing observed so far suggests
they will differ from the interim numbers above.

---

## 6. Ownership deviation

The A/B pair was built from a **frozen private snapshot** of the crate
(`/tmp/opencode/writer-strcmp/frozen`) rather than the live tree. Reason: a sibling agent
was editing `src/backend/metal_dispatch.rs` (mtime 00:29:15) *while* the first baseline
build was already running, and two `cargo build` processes were compiling `src/lib.rs`
concurrently against the same source tree — the exact contamination the brief warns about.
The snapshot freezes every non-owned file at one instant, so the two arms differ only by
the two patched files. The gate was run on the frozen-tree treatment binary for the same
reason; it isolates this change from the sibling's in-progress work.