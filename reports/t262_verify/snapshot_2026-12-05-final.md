# JX-IR test262 certification snapshot — 2026-12-05 (FINAL, combined release)

## Binary under test
- Release binary: `/mnt/sharedata/cargo-target/release/jx`
- sha256: `78bc1cb889618345a826b45e22f40c5246db0a85797e1f13d1fa80455864975e` (built 2026-12-05 11:05 UTC from the combined working tree)
- Harness: custom test262-harness with jx eshost agent (`/tmp/jx-test262-official`), run from the test262 root, glob `test/**/*.js`, `--threads 12 --timeout 8000`, no `JX_TRACE_TIER`
- Log: `/tmp/opencode/final-cert/full262/harness.log` (rc=0)

## Result
- **Ran 104,193 scenarios · 97,846 passed · 6,347 failed = 93.91%** (124 timeout lines)
- FAIL by area: built-ins 3,550 · language 1,374 · staging 869 · intl402 412 · annexB 132 · harness 10
- vs pinned Dec-1 baseline (93,530 / 89.77%): **+4,316 passes**
- vs Dec-4 snapshot (97,544 / 93.62%): **+302 passes**
- vs Agent B R2 binary (97,362): **+484 passes** — the combined release is the best measured so far
- Regression gate (1,100-sample): VERDICT OK, PASS=1092 FAIL=8, 0 newly-failing, 0 kernel mismatches
- Kernel checksums (all exact, default + vm-only + metal-only where admitted): fib=832040, mandelbrot=97350000, spectral=0, fannkuch=-29539, nbody=-5902
- vm-only fannkuch panic (value.rs:734, found by Agent D) NOT reproduced on this binary

## Notes
- 6,347 failures include host-stub-limited cases ($262.createRealm/detachArrayBuffer/IsHTMLDDA) — engine-side remainder is the known-gap list in snapshot_2026-12-04.md
- Metal: kernels 3/5 JIT + 3/5 AOT (fib/mandelbrot/spectral); corpus 35/60; artifacts carry JXGM+JXSM; `--backend=cranelift` CLI works (D3/D4 resolved)
- Disk: 68 GB free after cleanup (was 14 GB at audit)
