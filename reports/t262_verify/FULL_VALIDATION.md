# Full test262 validation (run at end of development)

## Rebuild the release binary (controller-owned; agents must not build release)

```bash
cd /home/azureuser/dataset/data/ky-jit/ir
env -u CARGO_BUILD_JOBS CARGO_TARGET_DIR=/mnt/temp/cargo-target cargo build --release --bin jx -q
sha256sum /mnt/temp/cargo-target/release/jx
```

## Run the full validation

```bash
/tmp/jx-262-agents/fullpack/run_full_validation.sh /mnt/temp/cargo-target/release/jx --with-node
```

Runs the official test262-harness over all of `test/language/*` and `test/built-ins/*`
(per-dir chunks, 12 threads, 8s timeout, frozen binary copy), optionally the node oracle,
plus the 5 kernel checksums and the custom regression gate. Results land in
`/tmp/jx-262-agents/fullrun-<timestamp>/summary.txt`.

## Saved baselines to compare against

- `/tmp/jx-language-execution.log` — class-only baseline (release): 7560/16906.
- `/tmp/jx-262-agents/agent{A,B,C}/jx.log` — official-harness batches A/B/C (release baseline):
  A 9349/20166 (46.4%), B 2373/4507 (52.7%), C 3032/6634 (45.7%).
- `/tmp/jx-262-agents/round2/` — mid-wave debug re-measure: A 56.8%, B 56.1%, C 50.3%.
- `/tmp/jx-262-agents/round3/REPORT.md` — release aec45695: A 56.7%, B 56.1%, C 50.2%, class-only 55.5%.
- `reports/t262_verify/snapshot_2026-11-20.md` — custom-harness full language sweep:
  92.93% overall / 90.88% positive (later waves: expressions 92.79%, statements ~95%).
- `reports/t262_verify/regress_gate.py` — 1100-test fast gate (VERDICT: OK at last run).

## Invariants (must hold on every run)

Kernel checksums: fib=832040, mandelbrot=97350000, spectral=0, fannkuch=-29539, nbody=-5902.
No SIGSEGV/SIGABRT; deterministic; no compiler panics.
