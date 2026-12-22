# Round 65 — Metal standalone artifact: the `jx_rt_*` family's emit-time gate widened

**Date**: 2026-12-03
**Files owned and edited**: `src/backend/llvm/emit.rs`, `tests/metal_artifact.rs`
**Scope**: programs referencing `jx_rt_call` (plus `jx_rt_pin_root`, `jx_rt_root_shape`)
now emit a standalone artifact instead of being refused at emit time.

---

## 1. The gap

A program whose lowering emits the indirect-call row (`jx_rt_call`) could not
produce a standalone artifact at all:

```
$ jx --tier=metal-only -o call call.js
artifact object leaves unresolved runtime symbols: jx_rt_call, jx_trap
exit=1        # no call, call.o, call.jxma
```

`attach_runtime_support` merges the freestanding support TU only when *every*
undefined symbol is in `RUNTIME_SUPPORT_SYMBOLS`; `jx_rt_call` was not, so the
merge was skipped and `verify_standalone_object` refused the object. The
refusal was correct — a standalone image has no host process to hand an
indirect call to — but it was also the *only* thing between the shape and an
artifact, because the support TU defined nothing for the family's three
host-only members.

## 2. The change

Two edits in `src/backend/llvm/emit.rs`, both in the artifact path only:

1. **`RUNTIME_SUPPORT_SYMBOLS`** (+ doc comment) — added `jx_rt_call`,
   `jx_rt_pin_root`, `jx_rt_root_shape`. These are exactly the three family
   members `backend::elf::RUNTIME_SUPPORT_SHIM_SOURCE` already defines as weak
   decliners for the *link* side.
2. **`runtime_support_source()`** (+ doc paragraph) — the same three weak
   decliners at the end of the C TU, after `jx_rt_same_root_object`:

   ```c
   __attribute__((weak)) long jx_rt_call(const void *block)
   { (void)block; return JX_RT_FALLBACK; }
   /* …jx_rt_pin_root, jx_rt_root_shape, identical… */
   ```

   Freestanding, no libc, ten bytes of code each, `JX_RT_FALLBACK` (1) — the
   protocol's refusal. Weak, so a real implementation in either TU wins
   without a duplicate-symbol link error. The signature
   `long f(const void *)` matches the lowering's `declare i64 @jx_rt_*(ptr)`
   (`backend/llvm/builder.rs:1548-1550`).

**`verify_standalone_object` was not touched.** It refuses on *undefined*
symbols, and it refuses any of them, listed or not. After the merge the three
names are defined, so it accepts them; an import outside the list still skips
the merge entirely and is still refused, named. The gate is exactly as strong
as before — the list grew by three names, it did not become advisory.

## 3. Measured behaviour (binary `7fcb00ae…`, `/mnt/sharedata/cargo-target/debug/jx`)

```
$ jx --tier=metal-only -o call call.js
metal artifact: call (entry=jx_func_0 ret=i64) object=8524B image=17192B manifest=379B externs=0
exit=0
$ nm -u call.o            # empty — the object imports nothing
$ nm call.o | grep jx_rt_call
0000000000000a30 W jx_rt_call        # weak, defined, 10 bytes
$ env -i ./call
runtime trap 18446744073709551615 (a guard failed)      # stderr; stdout empty
exit=1                                                     # clean exit, no signal
```

- **Determinism**: two more emits → object, manifest and image all
  byte-identical (`cmp` clean on all three).
- **Size delta**: the three decliners are 10 bytes of code each (30 total,
  plus three symbol-table entries) and they ride in *every* merged artifact,
  not just call-referencing ones — the scalar object program's artifact
  carries the same three copies. An artifact referencing `jx_rt_call` is the
  same size class as one that does not (8524 B vs 8580 B here).
- **The decline is honest, and it is the compiled tier's**: the in-memory
  Metal tier produces the identical trap line for the same program, and the
  reference interpreter answers `0`. The artifact carries the compiled tier's
  behaviour frozen at build time — decline included — rather than a wrong
  answer.

## 4. Tests

`tests/metal_artifact.rs`, new section 2c (all green; suite 52/52):

| Test | Pins |
|---|---|
| `an_indirect_call_program_now_emits_a_self_contained_artifact` | the shape emits; object imports nothing; the three family members are defined **and weak** (`st_info` binding) and ≤ 16 bytes each; manifest `extern_symbols` empty; `env -i` run exits 1 with the trap report on stderr and empty stdout; the same decline as the in-memory tier; the reference still answers `0` |
| `an_indirect_call_artifact_is_byte_identical_across_processes` | three separate `jx` processes → identical object, manifest, image; each image still declines identically |
| `the_call_decliners_cost_bounded_bytes_in_every_artifact` | per-symbol size ≤ 16 B, total ≤ 48 B; the fallback-return byte pattern (`endbr64; mov eax,1; ret`) appears once per decliner and only a handful of times; size class unchanged vs a scalar artifact |
| `an_import_outside_the_support_list_is_still_refused` | a real emitted object mutated into the shape an unadmitted-helper lowering would produce (a defined support symbol renamed to `jx_rt_concat` and turned into an import) is still refused, naming the gate and the symbol; the unmutated object passes its own gate first |

`src/backend/llvm/emit.rs` lib tests (module `backend::llvm::emit`, 11/11):

| Test | Pins |
|---|---|
| `a_family_member_import_merges_into_a_self_contained_object` | a synthetic standalone-artifact module importing `i64 jx_rt_call(ptr)` merges, verifies, and ships with nothing undefined; the decliner is defined and tiny |
| `an_import_outside_the_support_list_is_still_refused` | `jx_rt_call` **next to** `jx_rt_concat`: the merge is skipped for the pair and the refusal names both the gate and `jx_rt_concat` |

No JS program reaches emission with a non-listed symbol today — the scalar
bridge admits exactly the six helpers the list covers (`AllocObject`,
`CallFunction`, `LoadRootReference`, `ReadRootSlot`, `StoreRootReference`,
`StoreRootScalar`) plus `jx_trap`, and every other shape is declined earlier
("Metal scalar bridge: …"). The refusal path is therefore pinned at the level
where it is reachable: the synthetic module in the lib test, and the mutated
real object in the integration test.

## 5. Verification

| Check | Result |
|---|---|
| `cargo build --bin jx` | clean (warnings only) |
| `cargo test --test metal_artifact` | **52 passed, 0 failed** |
| `cargo test --lib backend::llvm::emit` | **11 passed, 0 failed** |
| `cargo test --lib backend` | 368 passed / 17 failed — **all 17 pre-existing and not mine**: `backend::x86_64::{kernel_spill_report, kernel_spill_counts_are_pinned, kernel_interference_graphs_are_chordal, simd::*}` fail with `Illegal return statement` (1:122), a frontend parse change from another agent's WIP in `src/frontend/` |
| Kernel checksums | fib=832040, mandelbrot=97350000, spectral=0, fannkuch=-29539, nbody=-5902 — **unchanged** |
| t262 gate (`regress_gate.py`) | PASS=1091 FAIL=9 (99.18%), kernels 0 mismatches; 3 newly-passing, 1 newly-failing (`super/call-proto-not-ctor.js`, `FAIL/fallback` — a `try`/`throw` + VM TypeError from the same frontend WIP; the artifact path is not exercised by the gate, and `runtime_support_source`/`attach_runtime_support` have no caller outside `emit.rs`) |

**Build-break note**: the shared lib-test build was broken four times during
verification by another agent's in-flight merge (`src/vm/temporal_round57.rs`
missing a `Value` import → cascade; then unresolved conflict markers in
`src/frontend/mod.rs`, then `src/lower/ast_to_ssa.rs`). Per the protocol I
waited and retried; the `cargo test --lib backend` numbers above are from the
run that completed on a clean build, before that merge reached those files.

## 6. What this does *not* do

- It does not implement C1. `jx_rt_call` still declines; the difference is
  that the decline now happens at run time inside a self-contained image
  instead of at emit time with no image at all.
- It does not change the in-memory path: `attach_runtime_support` returns
  early unless the module is the artifact path's `jx_metal_artifact`.
- It does not weaken `verify_standalone_object`, the driver's second gate in
  `src/bin/jx/llvm_entry.rs:6545`, or any declined-shape contract — a shape
  the compiled tier cannot answer is still refused, and the generic path
  still answers.