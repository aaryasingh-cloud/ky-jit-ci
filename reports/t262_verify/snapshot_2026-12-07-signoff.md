# JX-IR test262 release sign-off snapshot — 2026-12-07

## Binary
- Frozen cert10 debug binary `/tmp/opencode/metal-cert10/jx_frozen`, sha256 `914e60c47107aa0d79fb0c611759eff4564cabdb3a8b70b916f68688510a6f63`
- Harness: custom test262-harness w/ jx agent (`/tmp/jx-test262-official`), cwd=test262 root, glob `test/**/*.js`, `--threads 12 --timeout 8000`, no JX_TRACE_TIER
- Log: `/tmp/opencode/final-cert/full262-cert10/harness.log` (rc=0)

## Result
- **Ran 104,193 · 100,225 passed · 3,968 failed = 96.20%**
- vs pinned Dec-1 baseline (93,530 / 89.77%): **+4,695 passes**
- vs Dec-5 combined release (97,846 / 93.91%): +2,379
- Regression gate (1,100): VERDICT OK, 99.27%, 0 newly-failing, 0 kernel mismatches
- Kernel checksums exact on all engines: fib=832040, mandelbrot=97350000, spectral=0, fannkuch=-29539, nbody=-5902
- 0 panics/signals in the run; remaining failures = host-stub ($262.*) + known engine gaps (Temporal/ICU etc.)

## Metal state at sign-off
- Kernels 3/5 Metal JIT + 3/5 AOT (fib/mandelbrot/spectral); corpus 34/60, 0 mismatch
- AOT artifacts: libc-only, JXGM+JXSM+(.jx.spp) sections, deployed RSS 1,792 KiB, byte-deterministic
- `--backend=llvm|cranelift` CLI works; Cranelift ~12 MB less RSS, exact checksums
- fannkuch/nbody decline with precise named reasons (grow-arm slot mixing / overflow gate)
