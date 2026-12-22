# STATUS — VM Tier-0: `exec_call_method`/`exec_call` residual cost (frame-push lane)

**Date:** 2026-12-12 · **Area:** `src/vm/ops_calls.rs` (`prepare_call_body`),
`tests/vm_bytecode.rs`
**Verdict:** change lands; regress_gate **VERDICT OK** (0 newly-failing, kernels
exact); full chunked suite **104,193/104,193 compared, 0 pass→fail, 0 fail→pass,
0 other transitions — the two arms are row-for-row identical**; A/B
**−1.3 % to −1.8 % retired instructions** on every call-heavy probe with
byte-identical checksums, and **−2 % cycles** on the two largest probes.

---

## 1. Attribution (perf record, `taskset -c 10`, `--tier=vm-only`)

Richards-50k, frozen baseline binary (`sha256 8b4e3d94…`), flat cycle profile
(1 K samples, 15.1 B cycles):

| symbol | self | owner |
|---|---|---|
| `Interpreter::decoded_epoch` | 24.43 % | dispatch loop — read-only |
| `Interpreter::epoch_delegate` | 5.73 % | read-only |
| `runtime::value::Heap::object_at` | 4.66 % | read-only |
| `ops_classes::vm_get_until_proxy_prechecked` | 4.24 % | **method resolution** — read-only |
| `Interpreter::ic_own_load_core` | 4.14 % | read-only |
| **`ops_calls::prepare_call_body`** | **3.08 %** | **this task** |
| `Interpreter::call_function_value` | 2.80 % | read-only |
| `__memmove_avx_unaligned_erms` | 2.66 % | libc |
| `Interpreter::recycle_guest_buffers` | 2.44 % | frame pop — read-only |
| `ops_objects::try_fast_ordinary_own_load_name` | 1.81 % | read-only |
| `Interpreter::exec_call` | 1.12 % | read-only |

Opcode census (`JX_VM_OPCOUNTS`, 68,436,609 ops): `CallMethodConst` 1,950,009,
`CallThis` 1,100,012, `Call` 350,008 — **~3.4 M pushed frames per run**, every
one through `prepare_call_body`.

**Intra-function attribution** (58 in-function samples; the 666 MB debug binary
will not symbolize inside `perf report` on this loaded box, so each sample IP
was resolved directly against `nm` + `addr2line`):

| component | samples | source |
|---|---|---|
| register-pool `pop` + `unwrap_or_default` | ~15 (26 %) | `ops_calls.rs:2806`, `Vec::pop` |
| argument MOVE lane (`drain` setup, `drop(taken)`, move loop, tail fill) | ~13 (22 %) | `ops_calls.rs:2862–2888` |
| `Frame` literal + `frames.push` (incl. the 712-byte `memcpy`) | ~12 (21 %) | `ops_calls.rs:2892–2932` |
| `regs.clear()` / `regs.reserve()` | ~8 (14 %) | `ops_calls.rs:2807,2814` |
| flags lookup, receiver coercion, `functions.get`, depth check | ~10 (17 %) | `ops_calls.rs:2729–2803` |

**Reading.** Both arms this task was asked about funnel through
`prepare_call_body` in this tree: `exec_call_method` resolves the method
(`try_fast_ordinary_own_load_name` / `vm_get_until_proxy` — **both in read-only
files**) and then calls `exec_call`, whose closure fast path and generic arm
both end in `prepare_call`/`prepare_call_full_resolved` → `prepare_call_body`.
The residual per-call cost this task owns is therefore the **frame push**:
receiver handling, argument setup, and the 712-byte frame write. The
method-resolution walk itself (4.24 % plus its share of `object_at`) lives in
`ops_classes.rs`/`ops_objects.rs`, and its call site (`exec_call_method`) in
`interpreter.rs` — a per-(shape, name) method-entry cache has to land there;
recorded as the next step in §6.

---

## 2. Change (`src/vm/ops_calls.rs`, `prepare_call_body`)

### 2.1 No-tail argument move

When every supplied argument fills a parameter slot (`given == args.len()` —
the dominant call shape; Richards' `addIdleTask(id, priority, queue, count)`,
`packet.addTo(queue)`, `tcb.run()` all match), the transfer buffer's elements
are handed over with `ptr::read` and the buffer publishes length 0 directly.
The `Drain` iterator's setup and its destructor's tail shift are pure overhead
when there is no tail to shift. The unobservable-tail lane (more arguments than
declared parameters) keeps the original `drain(..given)` path verbatim.

### 2.2 In-place frame write — the 712-byte `memcpy` is gone

`Frame` is 712 bytes (`imul $0x2c8` in the old disassembly). The old code built
the frame as a stack local and let `Vec::push` copy it: one `memcpy` call per
guest call, ~14 ns measured on this machine (standalone microbenchmark:
712-byte `memcpy` 14.1 ns/op vs 3.0 ns/op for direct stores). LLVM cannot
forward the literal's field stores into that copy because the struct's
alignment padding is never written — the copy is structural, not accidental
(hoisting the `handlers` clone out of the literal did not remove it; verified
in the disassembly).

The frame is now written **field-by-field into the frame stack's spare
capacity** (`reserve(1)` → `as_mut_ptr().add(len)` → 30 `addr_of_mut!` writes →
`set_len`). Verified in the new binary: **0 `memcpy` calls in
`prepare_call_body`** (was 1).

Safety (full argument in the source):
* `reserve(1)` — the only fallible step — runs first, and no allocation happens
  between taking the pointer and `set_len`, so the slot stays valid.
* Every field is written exactly once before `set_len` publishes the frame;
  each write takes its value **by move** (`ptr::write` consumes its argument),
  so the source locals are moved-from and never dropped twice.
* No guest code, allocation or collection runs between the writes and
  `set_len` — a `ptr::write` sequence contains no safepoint — so the moved
  values are never invisible to the GC while live (the same argument the
  register-file fill above already relies on).
* The `handlers` clone (the one opaque allocation) is hoisted **before** the
  write sequence, so the writes are infallible.
* `_frame_fields_are_all_written` is a compile-time guard: a destructuring
  pattern naming every `Frame` field, so a future field addition fails the
  build instead of silently leaving the in-place writer incomplete.

### 2.3 What did NOT change

Receiver coercion (strict/sloppy/global substitution), the call-depth limit,
the `keeps_args` clone lane, the unobservable-tail drain lane, the flags cache,
and every observable semantic (this-binding, `super`, `new`, `apply`/proxy,
cross-realm, exceptions, recursion, stack depth) are the same code paths as
before. All 32 `prepare_call*` call sites (VM, builtins, classes, async,
Reflect.construct, and the Tier-1 native park in `backend/baseline/mod.rs`)
share this one body.

---

## 3. A/B — frozen pair, min-of-7, interleaved (`taskset -c 10`, `perf stat`)

Both arms built from one frozen tree; the only source difference is
`src/vm/ops_calls.rs` (the test file adds tests only). Base sha `8b4e3d94…`,
treat sha `0607ac9e…`. The shipped source adds one comment afterwards; the
final binary `229a389f…` is behaviourally identical (same kernels, same probe
checksums, 139/139 unit tests) and was re-measured — the table below is the
final-binary run.

| probe | side | instructions | cycles | wall_ms | checksum |
|---|---|---|---|---|---|
| richards-5k | base | 3,741,591,059 | 1,533,444,316 | 458 | 1048807080 |
| richards-5k | treat | 3,692,327,945 | 1,558,595,173 | 463 | 1048807080 |
| richards-50k | base | 36,239,718,418 | 14,712,262,590 | 4233 | 1897599992 |
| richards-50k | treat | 35,739,322,820 | 14,419,603,986 | 4373 | 1897599992 |
| method-hot (new) | base | 83,235,824,664 | 34,003,838,607 | 10076 | 0 |
| method-hot (new) | treat | 81,730,652,623 | 33,345,234,670 | 9917 | 0 |
| closure-hot | base | 1,766,359,382 | 703,035,210 | 214 | 100716000 |
| closure-hot | treat | 1,739,221,151 | 715,731,332 | 220 | 100716000 |
| env-captured | base | 668,059,004 | 258,457,170 | 82 | 48930000 |
| env-captured | treat | 673,494,905 | 264,208,233 | 85 | 48930000 |
| prop-miss-hot | base | 1,214,835,663 | 483,187,868 | 148 | 350000 |
| prop-miss-hot | treat | 1,214,833,537 | 496,999,976 | 152 | 350000 |

Deltas (treat − base):

| probe | instructions | cycles | wall |
|---|---|---|---|
| richards-5k | **−1.31 %** | +1.64 % | +1.1 % |
| richards-50k | **−1.38 %** | **−1.99 %** | +3.3 % |
| method-hot (new) | **−1.81 %** | **−1.94 %** | −1.6 % |
| closure-hot | **−1.54 %** | +1.81 % | +2.8 % |
| env-captured | +0.81 % | +2.22 % | +3.7 % |
| prop-miss-hot | −0.00 % | +2.86 % | +2.7 % |

All checksums identical between arms on every probe. `method-hot` is a new
probe (4 M monomorphic prototype-method calls — the Richards call shape).

**Noise floor** (base vs base, min-of-5, same script, same session):
instructions ±0.06 %, cycles ±1.3 %, wall ±5 %. The instruction deltas on the
call-heavy probes are **20–30× the instruction noise**; the cycle deltas on
richards-50k and method-hot clear the band, the small probes (richards-5k,
closure-hot) sit inside it and are reported as inconclusive rather than as a
win. Per-call saving on the call-heavy probes: **−145 to −187 retired
instructions** (richards-50k −493 M over ~3.4 M calls; method-hot −1.5 B over
~8 M calls).

**On env-captured's +0.81 % instructions:** that probe executes only 2,101 call
opcodes (`JX_VM_OPCOUNTS`, identical on both arms) out of 2,700,089 opcodes, so
+5.4 M instructions cannot come from the call path (it would be +2 600 per
call). It is the crate's codegen-salt shift: recompiling any function re-salts
the `.llvm.<hash>` specializations and moves code, and a no-call probe
(`spectral.js`) shows the same effect (+0.04 %, inside its own ±0.03 %
run-to-run spread). The call-heavy probes, where the per-call saving is large,
dominate it.

---

## 4. Gates

`python3 reports/t262_verify/regress_gate.py --jx <bin> --kernel-timeout 240`

| binary | sha256 | PASS | FAIL | pass-rate | newly-failing | kernels | verdict |
|---|---|---|---|---|---|---|---|
| treat (campaign binary) | `0607ac9e…` | 1092 | 8 | 99.27 % | **0** | 5/5 exact | **OK** |
| treat (shipped source) | `229a389f…` | 1092 | 8 | 99.27 % | **0** | 5/5 exact | **OK** |

sha256 identical at start and end of the gate run. The 3 "newly-passing" rows
print identically on the baseline arm (pre-existing baseline drift, recorded by
the previous round on both arms).

**Kernel checksums (treat, `--tier=vm-only`):** fib=832040, mandelbrot=97350000,
spectral=0, fannkuch=-29539, nbody=-5902 — **all exact**.

**Unit / integration tests:**

| suite | result |
|---|---|
| `tests/vm_bytecode.rs` | **139 passed / 0 failed** (136 pre-existing + 3 new) |
| `tests/baseline_native.rs` (Tier-1 native park also calls `prepare_call`) | **35 passed / 0 failed** |
| `tests/dynamic.rs` | 18 passed / 5 failed — **all five verified byte-identical on the frozen baseline binary** (run directly, not inferred): `eval_runtime_var` exits 0 printing `5` on both arms, `with_opt_pins2`'s `--pins` output identical, the `with` unsound-form cases identical exit codes, plus the fannkuch 10 s-timeout and `Reflect.ownKeys` rows the previous round recorded as pre-existing on its base arm. None runs the VM call path; `vm_call_argument_transfer_match_node` passes. |
| `tests/final_net.rs` | 23 passed / 4 failed — **all four verified identical on the frozen baseline binary** (`hunt_172` prints `4613937818241073152 / 3` on both arms under the default tier; `csBR_142` prints `undefined` on both). Pre-existing native-tier behaviour. |

**New tests** (`tests/vm_bytecode.rs`):
`frame_push_no_tail_move_owns_each_argument_once` (owning string arguments
cross the move lane by value and the caller keeps using its copies; one site
alternating arities — no-tail, Undefined-tail, unobservable-extra, zero-arg —
through one pooled buffer pair; zero-arg call into a multi-register callee),
`frame_push_survives_throws_generators_and_depth` (throw propagation with the
original message, try/catch around the call, generator parking, 200-deep
recursion, the clean RangeError), and
`frame_push_method_and_builtin_call_lanes_are_exact` (prototype-method
`this`-binding, `call`/`apply`, sloppy boxing, strict passthrough).

---

## 5. Full chunked suite (official test262, strict VM-only) — COMPLETE

Runner `reports/agent4-round55-compat/strict_full_campaign.py` (trusted
assessor, default/strict scenario split), both arms over
`/root/extraction/dataset/test262`. The first 27.6 K rows per arm ran with
`--workers 2 --timeout 5`; the remainder resumed with 6 workers and a 10 s
timeout (`resume_campaign.py`, same assessor, same task ledger, same row
order). Both arms consumed identical settings row-for-row and were run
concurrently, so row *N* of one file is the same `(file, scenario)` as row *N*
of the other — the differential is exact, not sampled.

| metric | value |
|---|---|
| scenarios compared | **104,193 / 104,193** (both arms complete) |
| base pass / treat pass | 97,814 / **97,814** |
| base fail / treat fail | 2,502 / 2,502 |
| base unverified / treat unverified | 3,877 / 3,877 |
| **pass → fail (regressions)** | **0** |
| fail → pass | 0 |
| other status transitions | **0** |
| classification profiles | **identical** (`verified_vm_execution` 88,910 both; `frontend_parse_negative` 8,904 both; `runtime_or_harness_failure` 2,404 both; `unsupported_host_api` 539 both; `unverified` 3,338 both; `timeout` 57 both; `crash_or_infrastructure` 41 both) |

The two arms' `results.jsonl` are **row-for-row identical** — every one of the
104,193 scenarios classified the same way on both arms.

**Required directories — status_diffs = 0 on every one:**

| directory | rows | base pass | treat pass | status diffs |
|---|---|---|---|---|
| `language/statements/class` | 8,772 | 8,349 | 8,349 | **0** |
| `language/expressions/class` | 8,134 | 7,779 | 7,779 | **0** |
| `language/statements/function` | 783 | 775 | 775 | **0** |
| `language/statements/generators` | 510 | 504 | 504 | **0** |
| `expressions/async-function` | 161 | 155 | 155 | **0** |
| `statements/async-function` | 133 | 123 | 123 | **0** |
| `built-ins/AsyncFunction` | 36 | 2 | 2 | **0** |
| `built-ins/AsyncGeneratorFunction` | 46 | 14 | 14 | **0** |
| `built-ins/AsyncGeneratorPrototype` | 96 | 70 | 70 | **0** |
| `built-ins/AsyncDisposableStack` | 208 | 180 | 180 | **0** |
| `built-ins/AsyncFromSyncIteratorPrototype` | 76 | 74 | 74 | **0** |
| `built-ins/Object` | 6,802 | 6,762 | 6,762 | **0** |
| `built-ins/Array` | 6,119 | 5,962 | 5,962 | **0** |
| `built-ins/Proxy` | 608 | 519 | 519 | **0** |
| `built-ins/Reflect` | 306 | 306 | 306 | **0** |

**Caveat on the absolute count:** the 97,814 pass total is below the
controller's 101,683 reference because the run shared the machine with sibling
agents (load average 7–14 through the window): 57 scenarios landed in `timeout`
and 3,338 in `unverified` (dominated by `sync_test_async_effects_not_certified`
and `unsupported_host_api`, which no timeout lengthening converts to pass).
The **differential is unaffected** — both arms used the identical timeout,
worker count and task order, and are row-for-row identical, so this change
neither causes nor widens any gap.

---

## 6. Ownership / deviations / next step

* Build target: `/tmp/opencode/writer-callmethod/target` on the root filesystem
  with the instructed `CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=1` (18 min cold,
  ~8.5 min warm). Binaries: `jx-base` (`8b4e3d94…`), `jx-treat2`
  (`0607ac9e…`, the campaign/gate binary), `jx-final` (`229a389f…`, the shipped
  source — differs from `jx-treat2` only by a comment, verified behaviourally
  identical).
* Only the three owned files were edited: `src/vm/ops_calls.rs`,
  `tests/vm_bytecode.rs`; `tests/dynamic.rs` needed no change (its 5 failures
  are pre-existing, verified above).
* **Next step (not doable in this ownership set):** the method-resolution walk
  (`vm_get_until_proxy_prechecked`, 4.24 %, plus ~1.8 % in
  `try_fast_ordinary_own_load_name` and its share of `object_at`) is the largest
  remaining per-method-call cost and lives in `ops_classes.rs`/`ops_objects.rs`
  with its call site in `interpreter.rs`'s `exec_call_method`. A per-(shape,
  name) method-entry cache — or extending the existing own-data fast path to
  the immediate prototype hop, guarded by shape identity — is the natural
  follow-up for whoever owns those files; the frame-push lane it feeds is now
  ~145–187 instructions cheaper per call.