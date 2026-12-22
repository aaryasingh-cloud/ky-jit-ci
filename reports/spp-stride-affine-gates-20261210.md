# JX SPP/UDDP proof-driven loop optimization — Dec 10, 2026

Evidence snapshot UTC: 2026-12-10T16:07:52+00:00. Git `main` HEAD: `22ca8d0`.

## Committed changes

- `04b2795`: reject ambiguous and inexact affine iteration domains.
- `faf0b20`: discover signed non-unit strides, derive reachable bounds with safe-integer checks, correct T5 inclusive/reversed guard normalization.
- `3dc8bf9`: reject inexact floating loop constants and negative zero before converting to i64.
- `3a0eca1`: reject duplicate buffer descriptors (parallel SPP agent's commit).
- `22ca8d0`: add 1D–4D independent dependence-certificate oracle tests.

## Verified gates

- **Integrated Cargo extractor**: 8/8 passed (`cargo test --lib opt::spp_affine_extract::tests`). Includes duplicate-buffer test. Evidence: `/mnt/kyvelix-builds/spp-finalize-20261209/duplicate-buffer-integrated-tests.log`.
- **Isolated source-function axis tests**: 3/3 passed; the actual axis derivation with T5 trip-count function. Evidence: `/mnt/kyvelix-builds/spp-stride-admission-20261210/stride-isolated-test.log`.
- **Isolated T5 guard and floating-bound tests**: 5/5 passed, including bounded exhaustive comparison/trip-count oracle. Evidence: `/mnt/kyvelix-builds/spp-stride-admission-20261210/t5-bound-tests.log`.
- **Real mathematical producer and independent verifier**: 5/5 passed in lightweight Rust harness using actual `src/opt/spp_affine_math.rs` and `src/verify/spp_affine.rs`, with 3,000 deterministic 1D–4D randomized oracle cases. Evidence: `/mnt/kyvelix-builds/spp-stride-admission-20261210/multidim-isolated-test.log`.
- **Guest VM-only smoke**: Node and JX stdout exactly matched for non-unit forward/reverse loops, nested typed-array writes and safe-integer edge cases; repeated with opt-in SPP/preflight environment flags. Evidence: `/mnt/kyvelix-builds/spp-stride-admission-20261210/{node-signed-loop,jx-signed-loop,jx-signed-loop-optin}.out`. The release JX binary is not a reproducible build of this exact Git HEAD, so this is semantic smoke only.

## Gates not yet signed off

- The integrated `opt::pipeline::spp_stride_domain_tests` library test was compiling in the shared `target-vmcpy` directory; **not yet reported passed**. Log: `/mnt/kyvelix-builds/spp-stride-admission-20261210/stride-unit.log`.
- The integrated `the_spp_stage_discovers_signed_nonunit_strides_without_rewriting_guest_code` test is queued behind the shared Cargo lock; **not yet reported passed**. Log: `/mnt/kyvelix-builds/spp-stride-admission-20261210/stride-pipeline.log`.
- New `tests/spp_multidim_oracle.rs` passed the actual two-module isolated harness, but a full-crate `cargo test --test spp_multidim_oracle` remains pending.
- Full Test262 regressions and fixed-SHA release build with Node/V8 throughput, instructions, cache misses, memory and startup: **not run for this commit set**.
- No general native execution or SIMD/multicore expansion is authorized merely by these mathematical proofs; P0 backing lease, VM rooting, source/bytecode binding, guard and deopt contracts remain independent.

## Coordinated next steps

1. Finish queued Cargo integration checks and identify any source SHA mismatches or concurrent build failures.
2. Bind general PC-SSA induction/affine access facts and full source-effect inventory to independently replayed M0 packets, rather than inferring execution permission from an AST pattern.
3. Establish guarded scalar native lowering with VM-owned backing, exact bounds, GC roots and no-guest-effects-before-fallback; then evaluate SIMD/multicore profitability.
4. Run matched Test262 and V8 differential benchmark gates on a pinned release binary.

## Source snapshot SHA-256

```
0ac935e584b32e3857054275147bfdee1b2a6a762bde9912e937a025d211d43a  src/opt/pipeline.rs
8435eb49b79937d824bf67a0470651651c9d024fbe187fe83e9d631fbd209723  src/opt/t5_loop.rs
58449428c2c7d6b13f0bf1079792ba2cb9cd7181aa1234556b64500a3abacaff  src/opt/spp_affine_extract.rs
71eff6e197ba83b5cbe734e1af1d3e4eb0816db9cb2b84ea527e9725869fae33  src/opt/spp_affine_math.rs
f62a9e9ba68df66c1dd275423c615571bd5658a9b096ba2b79429a384138ba33  tests/verify/pipeline.rs
4f30dd31f07ea337d6333647d69f561c8421cbb6c325a5ef926f020908c266ac  tests/spp_multidim_oracle.rs
```

**Concurrency warning:** Parallel agents have uncommitted source edits, especially `src/opt/spp_affine_math.rs`. The above SHA snapshot is evidence only; it does not claim those edits are committed or integration-clean.


## Continuation: CFG closure and bounded multidimensional admission

Evidence captured 2026-12-10T16:19:09+00:00 at `main` HEAD `6ea589c`.

- **Commit `440b138`**: T5 requires a true body edge, a unique unconditional latch and absence of early-exit paths; the iteration inventory excludes post-loop blocks. Four isolated CFG tests passed against the modified T5 reachability and extent functions; full-crate CFG regression cases are not yet signed off.
- **Commit `6ea589c`**: PC-SSA SPP stage now *discovers* bounded rectangular nests with 1–4 unique signed-stride IVs and at most 1,000,000 iteration points; it does not grant native permission. Six isolated axis tests passed using the modified producer and T5 trip-count implementation.
- **Integrated Cargo gate**: `cargo test --lib opt::pipeline::spp_stride_domain_tests` passed **3/3** for the earlier signed-stride snapshot; the three newly added multi-axis tests are only isolated-verified.
- **Integrated extractor gate**: `cargo test --lib opt::spp_affine_extract::tests` passed **8/8**.
- **VM-only differential smoke**: Node/V8 and JX produced equal output with and without SPP opt-in environment flags. This does not demonstrate native execution or release-head parity.
- **Still pending**: full `tests/verify/pipeline.rs` integration including the CFG and 2D admission tests; `tests/spp_multidim_oracle.rs` full-crate integration; Test262; source-verified scalar native lowering, SIMD, multicore, stable release binaries and matched V8 profiling.
- **Independent safety gate**: `src/verify/spp.rs::verify_complete_cross_iteration_safety` still refuses unsupported multidimensional write-index relations. Native permission is not inferred from discovered T5 nest domains.

### Source SHA-256 after continuation

```
a866726a37d7ad33ff8f4db0c8b3677e5ea74320799c1dcc6da1397c740ba581  src/opt/t5_loop.rs
0e529f9cdfd88e8b4e9a0dab13512574e7e26e78fe40827a733923006eb17b57  src/opt/pipeline.rs
611d8b222629bd2ad5d454d90c76a3aa48e9349593c1e0e6d1bf2fecdf7d1fcf  tests/verify/pipeline.rs
```

The SPP affine-math source is concurrently edited by a different agent; it was not changed by this continuation. Logs are under `/mnt/kyvelix-builds/spp-stride-admission-20261210/`.


## Continuation: independent legacy-native source guards

Snapshot: 2026-12-10T16:39:38+00:00; source commit `14f540a`.

- `9785e9d`: Independent native vector/parallel gate refuses read-only multi-axis, constant-index and non-unit-stride plans on the legacy code path. `i64::MIN` negation now uses checked arithmetic.
- `0d4408f`: Match the requested induction base to the unique literal initializer of its actual PC-SSA header phi; reject fabricated, ambiguous or nonintegral initial values.
- `72068aa`: Reconstruct the exact legacy counted-loop trip domain, checked exit and unconditional latch from the real header comparison/IR, refusing a narrowed or widened request, a reversed branch, early exit or misplaced recurrence.
- `14f540a`: The source guard must execute in the loop header, its bound must dominate and precede that guard, and the initializer must dominate the loop header. Identical numeric literals in the wrong block do **not** count as proof.

### Verified source-function and integrated gates

- legacy native index shape 3: **3/3 passed**.
- literal induction initial 3: **3/3 passed**.
- legacy source header 5: **5/5 passed**.
- guard and dominance 7: **7/7 passed**.
- signed stride pipeline 1: **1/1 passed**.

The source-helper tests compile and run the actual changed functions with controlled local type/CFG adapters. They are **not** equivalent to the full JX crate test. The signed-stride pipeline test is an actual JX integrated test.

### Pending gates (not yet signed off)

- The full `tests/verify/spp.rs` integration suite for the latest verifier commits is still building: `/mnt/kyvelix-builds/spp-stride-admission-20261210/spp-verifier-integrated.log`. Compile snapshot may predate latest commits. Verify binary source hashes before trusting a pass.
- The full `tests/spp_multidim_oracle.rs` integration remains queued: `/mnt/kyvelix-builds/spp-stride-admission-20261210/multidim-oracle.log`.
- The `spp_pipeline_discovers_two_level_rectangular_nests_as_candidates_only` test fails with an **older crate snapshot**, although both the initial and post-pass PC-SSA representations contained the same valid two-axis nest. Do not credit the `6ea589c` multi-axis source to the stale binary; rebuild at or after its commit.
- Full Test262, native end-to-end scalar/AVX2/multicore, deopt/GC/BackingLease and fixed-head throughput/RSS/retired-instruction profiling against Node/V8 remain unverified.
- No native execution permission was derived from multi-axis discovery or affine mathematical certificates alone.

### Relevant source hashes

```
569094bd15df84b17fd51d2706ba295bea4048af5e58636cf8aba7d21867422f  src/verify/spp.rs
8c97787bfa22e94cd2949fbf71047cdf986d74324241a8dd5ad31e724a4a4114  tests/verify/spp.rs
```

The other agent's existing uncommitted `src/opt/spp_affine_math.rs` edits were not changed here.


## Continuation: source-derived backing and exact signed-stride lattice

Evidence UTC: 2026-12-10T16:47:39+00:00; committed branch HEAD: `9d4f725`.

- `da16221`: correct the header-local bound test's schedule inventory. A probe linked against an **older** JX rlib accepted the positive rescheduled case but failed the expected rejection of a late header bound; that older library predates the new independent source-bound guard. This probe is **not** a latest-source regression pass.
- `615bcf1`: `spp_affine_preflight` re-derives immutable TypedArray length and element kind from an ordered source-entry `Const(Int)` → `AllocArray` → `TypedArrayKind` chain. Reject forged `BufferDesc.len/elem`, absent/duplicated kinds, dynamic/external views, unsafe-integer lengths and misordered SSA definitions. `None` request length is accepted only if the actual source can establish an exact immutable extent; this is a mathematical preflight, **not** native-entry permission.
- `9d4f725`: `spp_affine_extract::derive_axes` now requires `distance % abs(stride) == 0` for positive, negative and multidimensional induction domains. No rounded-down or nonvisited claimed endpoints may enter a byte-dependence certificate; the independent safe-integer exit check remains.

Verification:
- Source-extracted entry-extent tests: **6/6 PASS** (`spp-source-extent-tests.log`).
- Same production helper and 6 tests compiled with **real JX PC-SSA, TypeTag and ValueDefinition types** from the cached `libjx_ir.rlib`: **6/6 PASS** (`spp-source-extent-real-types-tests.log`). This establishes API/type compatibility, but the cached rlib itself is not a current-head full release.
- Source-extracted signed-step axis tests, including exact/forged endpoints, `i64` safety and one bad nested axis: **5/5 PASS** (`spp-exact-axis-grid-tests.log`).
- `rustfmt --emit stdout` syntax checks and `git diff --check` clean for each committed source file.

Build limitation: earlier `spp-verifier-integrated.log` and `multidim-oracle.log` are stale and their originating shell jobs are no longer active. A new full-current-source Cargo test run, Test262, native scalar/AVX2/parallel execution, deopt/GC/BackingLease and fair V8/Node performance comparisons remain **unverified**. Multiple other agents are currently building Rust on the same resource-constrained VPS.

Source hashes:
```
bb8a26b8abbba9a9864782f9126cf3a3322c7466c0ef36cf3d0856a834a6f38c  src/opt/spp_affine_preflight.rs
6e9d61316cee0682300ca9d2ee870d8485231945d6711f76b658ac386f803d78  src/opt/spp_affine_extract.rs
569094bd15df84b17fd51d2706ba295bea4048af5e58636cf8aba7d21867422f  src/verify/spp.rs
d21940df0986c69a7a917308e88a3092253f472dc129ddfd0d2ca13fb0030d27  tests/verify/spp.rs
```

Concurrent agents' uncommitted `src/opt/spp_affine_math.rs` changes are outside these commits.
