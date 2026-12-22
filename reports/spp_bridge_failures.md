# SPP Bridge Test Failures — Diagnosis & Routing

**Date**: 2026-11-12
**Diagnosed by**: main-session agent (read-only; `src/spp_bridge.rs` and `src/backend/x86_64.rs` simd are the frozen SPP domain)
**Scope**: the 3 failing tests in `tests/spp_bridge.rs`

## Summary

| Test | Consistently failing? | Feature-sensitive? | Root-cause class | Recommended owner action |
|---|---|---|---|---|
| `runtime_bounded_maps_over_several_bases_certify_and_vectorize` | Yes (fails isolated AND in full run) | No (same with/without `llvm-backend`) | **(d) Environment / target feature** | Add a SIMD-availability SKIP guard, or re-target the test to f64 elements |
| `scalar_operands_broadcast_when_they_are_loop_invariant` | Yes | No | **(d) Environment / target feature** | Same |
| `the_vectorizer_takes_a_flattenable_depth2_plan_and_refuses_the_rest` | Yes | No | **(d) Environment / target feature** | Same |

**All 3 failures share ONE root cause.** This is not three bugs and not a code regression — it is a host-CPU capability gate that the tests do not account for.

## Root cause (single, shared)

`src/backend/x86_64.rs:6407` `simd_available(f64_lanes: bool, lanes: i64) -> bool`:

```rust
if !is_x86_feature_detected!("avx2") { return false; }
if lanes >= 8 {
    return is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx512dq");
}
if f64_lanes { return true; }
// Integer lanes require AVX-512 for 64-bit multiply (vpmullq).
// AVX2 only has 32-bit packed multiply (vpmuldq/vpmuludq).
is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("avx512dq")
```

**Host CPU**: 12th Gen Intel Core i5-1240P (Alder Lake-P) — has **AVX2**, does **not** have AVX-512.
Verified: `grep -o avx2 /proc/cpuinfo` → present; a standalone `rustc` binary prints `avx2=true, avx512f=false`.

Consequences, exactly matching the observed failures:

- **f64-element loops vectorize** (`f64_lanes == true` → `return true` after the AVX2 check). Every vectorization test in the file that uses float literals passes (e.g. the tests at `tests/spp_bridge.rs:692`, `:2353`, `:2588` use `[1.5,2.5,3.5,4.5]`).
- **Integer-element loops do NOT vectorize** on this host: `f64_lanes == false`, `lanes == 4` (< 8), so the function falls through to the AVX-512 requirement and returns `false`. The caller at `src/backend/x86_64.rs:7682-7686` then bails:

```rust
eprintln!("DEBUG: lanes = {}, simd_available = {}", lanes, simd_available(f64, lanes));
if !simd_available(f64, lanes) {
    eprintln!("DEBUG: simd_available failed");
    return None;   // no vectorization plan → test assertion fails
}
```

All 3 failing tests use **integer** arrays, so all 3 hit this path. The runtime evidence is unambiguous — each failure is preceded by `DEBUG: lanes = 4, simd_available = false` and `DEBUG: simd_available failed`.

## Per-test detail

### 1. `runtime_bounded_maps_over_several_bases_certify_and_vectorize`

- **Fails at**: `tests/spp_bridge.rs:2035` — `assert!(vectorizes(one_src));`
- **Program**: `function f(a,n) { for (let i=0;i<n;i=i+1) { a[i]=a[i]+1; } } let a=[1,2,3,4,5,6,7,8]; f(a,8); print(a[7]);`
- **Element kind**: integer (`[1,2,3,...]`) → `f64_lanes = false` → AVX-512 required → refused on this host.
- Everything *before* the vectorize assertion passes (bound is a runtime value, one base, one in-bounds clause, no disjoints) — the plan is built correctly; only the final "does it vectorize" step is CPU-gated.
- **Fix**: guard the assertion with the same SIMD-availability predicate the emitter uses (expose it from `src/backend/x86_64.rs`, or check `is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("avx512dq")` in the test) and `println!("SKIP: ...")` per the file's existing convention (`tests/spp_bridge.rs:45` documents that a case needing an absent capability prints `SKIP` rather than failing). Alternatively re-target the test to a float array.

### 2. `scalar_operands_broadcast_when_they_are_loop_invariant`

- **Fails at**: `tests/spp_bridge.rs:2375` — `assert!(vectorizes("function f(a,n) { let k=3; let c=5; for (let i=0;i<n;i=i+1) { a[i]=a[i]*k+c; } } let a=[1,2,3,4,5,6,7,8]; f(a,8); print(a[7]);"));`
- **Element kind**: integer (`[1,2,...,8]`, `k=3`, `c=5`) → same AVX-512 gate. Note this test also exercises the integer multiply path (`a[i]*k`), which is precisely the `vpmullq` operation AVX2 lacks.
- **Fix**: same as #1. (The scalar-broadcast logic itself is not implicated — the plan is built, then refused at the width check.)

### 3. `the_vectorizer_takes_a_flattenable_depth2_plan_and_refuses_the_rest`

- **Fails at**: `tests/spp_bridge.rs:1669` — `"the vectorizer refused a flattened depth-2 plan"` (an `assert!(..., "...")` / `panic!`-style failure, not a bare `assert!`).
- **Program**: `let a=[0,0,0,0]; let b=[1,2,3,4]; let c=[10,20,30,40]; for (let i=0;i<2;i=i+1) { for (let j=0;j<2;j=j+1) { a[i*2+j]=b[i*2+j]+c[i*2+j]; } }`
- **Element kind**: integer → same AVX-512 gate. The debug trace shows the plan being fully resolved (`resolve_def`/`resolve_inner` all succeed) before the width check refuses it.
- **Fix**: same as #1. Note this test's *name* says "and refuses the rest" — its intent is that a flattenable depth-2 plan IS taken while non-flattenable ones are refused; the refusal it observes is the CPU-width refusal, not the flattenability refusal, so the test cannot distinguish its intended case on this host without the skip guard.

## Verification performed

| Check | Command | Result |
|---|---|---|
| Full spp_bridge suite (default features) | `cargo test --test spp_bridge --target-dir /mnt/sharedata/tmp/opencode/target-sppdiag -- --test-threads=1` | 30 passed / **3 failed** |
| Same, with `llvm-backend` | `cargo test --test spp_bridge --features llvm-backend --target-dir /mnt/sharedata/tmp/opencode/target-sppdiag2 -- --test-threads=1` | 30 passed / **3 failed** (identical) |
| Each failing test in isolation | `cargo test --test spp_bridge ... -- --test-threads=1 <name>` (×3) | **all 3 fail** — consistently, not load-flaky |
| `simd_available failed` occurrences | grep in both logs | exactly 3 (one per failing test) |
| Host CPU features | `/proc/cpuinfo` + standalone `rustc` probe | AVX2 **yes**, AVX-512 **no** |
| Kernel checksums | `cargo test --lib ... e2e::test_e2e_numeric_kernels -- --test-threads=1` | ok (fib=832040, mandelbrot=97350000, spectral=0, fannkuch=-29539, nbody=-5902) |

**Not load-flaky** (unlike `backend::x86_64::simd::simd_the_shape_describes_what_it_will_emit`, which passes 3/3 isolated and only flakes under full-suite parallel load).

## Routing (message for the SPP-domain owner)

> The 3 `tests/spp_bridge.rs` failures (`runtime_bounded_maps_over_several_bases_certify_and_vectorize`, `scalar_operands_broadcast_when_they_are_loop_invariant`, `the_vectorizer_takes_a_flattenable_depth2_plan_and_refuses_the_rest`) are **not implementation bugs** — they are a host-CPU capability gate the tests don't account for. All 3 use **integer**-element arrays; `simd_available(false, 4)` at `src/backend/x86_64.rs:6407` requires AVX-512 (`avx512vl` + `avx512dq`) for 64-bit packed integer multiply (`vpmullq`), and this host (i5-1240P, Alder Lake-P) has AVX2 only. f64-element vectorization tests all pass because `f64_lanes == true` returns true after the AVX2 check.
>
> Fix belongs in the **tests** (your domain), not the emitter: add a SIMD-availability guard to those 3 tests that prints `SKIP:` per the convention already documented at `tests/spp_bridge.rs:45`, or re-target them to float arrays. Suggested guard: expose `simd_available` (or a narrower `int_lanes_vectorizable()`) from `src/backend/x86_64.rs` so the test asks the same question the emitter asks, rather than duplicating the `is_x86_feature_detected!` list.
>
> No action needed on the emitter — refusing integer vectorization without AVX-512 is correct (AVX2 has no 64-bit packed multiply), and the scalar fallback keeps results correct.
