# JX-IR test262 release sign-off snapshot — 2026-12-09

## Binary
- Frozen cert12 debug binary `/tmp/opencode/metal-cert12/jx_frozen`, sha256 `acb9fe90e4333e562122f373b61ae08ef4ae391eaec76d5be081bd17a713b8e0`
- Harness: custom test262-harness w/ jx agent, cwd=test262 root, glob `test/**/*.js`, `--threads 12 --timeout 8000`, no JX_TRACE_TIER
- Log: `/tmp/opencode/final-cert/full262-cert12/harness.log` (rc=0)

## Result
- **Ran 104,193 · 101,577 passed · 2,616 failed = 97.52%**
- vs pinned Dec-1 baseline (93,530 / 89.77%): **+8,047 passes**
- vs Dec-7 sign-off (100,225 / 96.20%): +1,352
- Regression gate (1,100): VERDICT OK, 99.27%, 0 newly-failing, 0 kernel mismatches
- Kernel checksums exact on all engines: fib=832040, mandelbrot=97350000, spectral=0, fannkuch=-29539, nbody=-5902
- 0 panics/signals; remaining failures = host-stub ($262.*) + known engine gaps

## Metal state at sign-off
- Kernels 3/5 Metal JIT + 3/5 AOT (fib/mandelbrot/spectral); corpus 36/60, 0 mismatch
- AOT artifacts byte-identical across certs, libc-only, JXGM+JXSM+(.jx.spp), deployed RSS ~1.7 MiB
- `--backend=llvm|cranelift` CLI works; Cranelift ~12 MiB less RSS, exact checksums
- fannkuch/nbody decline with precise named reasons (flips accumulator unbounded — no sound bound exists; nbody Float/Float element typing)
