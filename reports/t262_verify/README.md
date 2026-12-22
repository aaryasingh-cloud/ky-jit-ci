# t262_verify — persistent test262 verification & regression gate

Durable home for the test262 harness, the full-sweep scoreboards, and the fast
fixed-sample regression gate. Everything here is data/scripts only — no `src/`
or build changes. The old `/tmp/opencode` copies were wiped; this directory is
the durable replacement.

- Binary under test: `/mnt/temp/cargo-target/debug/jx`
  (sha256 at gate time: `73543177ec3816f01aa7f8fe5f5e902bd9dcf95dabd4ac92e621d9b50d089950`,
  stable start→end across all runs on 2026-11-19; agents rebuild it concurrently,
  so the gate records sha256 at start and end of every run and warns on change)
- test262 root: `/home/azureuser/dataset/test262`

## Fast regression gate (the <70s gate)

```bash
cd /home/azureuser/dataset/data/ky-jit/ir
python3 reports/t262_verify/regress_gate.py                 # gate vs baseline
python3 reports/t262_verify/regress_gate.py --write-baseline # (re)write baseline
```

- Reads `regression_list.txt` (fixed sample, one absolute test path per line),
  builds each test with `t262_verify_run.build_source`, runs `jx` on it
  (24 workers, 10s timeout), classifies with the same rules as the harness
  (`t262_verify_run.classify`: positive passes iff rc==0; negative passes iff
  rc!=0), and checks the 5 kernel checksums by running
  `bench/jx/{fib,mandelbrot,spectral,fannkuch,nbody}.js` from the ir root
  (fib=832040, mandelbrot=97350000, spectral=0, fannkuch=-29539, nbody=-5902).
- First run (or `--write-baseline`) writes `regression_baseline.txt`.
  Later runs print per-file deltas (newly-passing / newly-failing) + kernel
  mismatches and end with `VERDICT: OK` (exit 0) or `VERDICT: REGRESSION`
  (exit 1 on any newly-failing test or kernel mismatch).
- Every run rewrites `regression_last_results.txt` (canonical sorted result
  lines, no timestamps) so repeated runs can be `diff`ed for determinism.
- Options: `--jx --root --ir-root --list --baseline --results-out --workers
  --timeout --kernel-timeout` (defaults are the paths above).

### Regression sample (`regression_list.txt`, seed 42 — see `regression_list.meta.txt`)

1100 lines = **700 currently-passing positives + 300 currently-failing
positives + 100 negatives**, sampled with `random.Random(42)` from
`test/language/{expressions,statements}` (20,620 files; 4,765 skipped for
module/async/raw flags). Pass set = all files minus the failed lists of a
**fresh** run-mode sweep (kept in `/tmp/t262_gate/{expr,stmt}_failed.txt`;
`/tmp` is volatile — regenerate with the command below), minus skips.
Rebuild the list with:

```bash
python3 reports/t262_verify/make_regression_list.py \
    --expr-failed /tmp/t262_gate/expr_failed.txt \
    --stmt-failed /tmp/t262_gate/stmt_failed.txt
```

### Gate status (2026-11-19, binary sha256 `73543177…`)

- Baseline: **800 PASS / 300 FAIL / 0 SKIP = 72.73% pass rate** (by design:
  the 700 sampled passing positives + 100 negatives pass, the 300 sampled
  failing positives fail). All 5 kernels OK.
- Wall time: **11.4s** per run (limit 70s).
- Determinism: 3 consecutive runs produced **byte-identical**
  `regression_last_results.txt` and identical stdout (`VERDICT: OK`, rc=0).
- Alarm validation: flipping one baseline FAIL→PASS entry →
  `newly-failing: 1` + `VERDICT: REGRESSION`, exit 1; flipping a baseline
  `KERNEL fib` value → `kernel mismatches: 1` + `VERDICT: REGRESSION`, exit 1.
  Baseline restored byte-identical afterwards (sha256
  `022229c4bf1fc6a4291d45e34944458a0c2b859398933cf947076b8e178c47ca`), post-restore
  run `VERDICT: OK`.

## Harness & scoreboard scripts

- `t262_verify_run.py` — the runner (do not modify). CLI:
  `python3 t262_verify_run.py --jx <bin> --root <test262> --dir <abs test dir> --out <prefix> [--check] [--workers 24] [--timeout 10]`.
  Writes `<prefix>_failed.txt` (path, category, stderr), `<prefix>_failures.txt`
  (category counts), `<prefix>_result.json` (totals/pos/neg %). Importable:
  `build_source(path, harness_dir)`, `classify(rc, stderr, negative)`,
  `clean_stderr`, `SKIP_FLAGS`.
- `run_scoreboard.py` / `run_scoreboard2.py` — full `language/` scoreboard
  drivers (all 28 dirs + `--check` + kernels + false-pass audit →
  `scoreboard_results.json`, `scoreboard_log*.txt`). Historical: they hardcode
  the old release binary/test262 paths; for fresh sweeps call
  `t262_verify_run.py` directly, e.g.:
  `python3 reports/t262_verify/t262_verify_run.py --jx /mnt/temp/cargo-target/debug/jx --root /home/azureuser/dataset/test262 --dir /home/azureuser/dataset/test262/test/language/expressions --out /tmp/t262_gate/expr`
- `make_regression_list.py` — rebuilds `regression_list.txt` + meta from fresh
  failed lists (above).
- `regress_gate.py` — the gate (above).
- `v2_run_*`, `v2_check_*`, `sanity_*` — per-dir sweep outputs from earlier
  scoreboard runs; `VERIFICATION_REPORT.md`, `debug_baseline_2026-11-18.txt`,
  `debug_taxonomy_2026-11-18.md` — earlier verification write-ups.

## Headline numbers

From `/tmp/opencode/t5_baseline.txt` (t5 re-baseline, 2026-11-19, run mode):
**language/ overall 91.77% (16964/18485), positive 89.38% (12702/14211),
negative 99.72% (4262/4274)**.

Re-measured 2026-11-19 (fresh run-mode sweep of expressions+statements with the
current debug binary, sha256 `73543177…`, start=end; outputs in
`/tmp/t262_gate/expr*_result.json`, `stmt*_result.json`):

| dir | total | run | passed | overall | positive | negative | time |
|-----|-------|-----|--------|---------|----------|----------|------|
| expressions | 11218 | 8973 | 8251 | **91.95%** | **89.61%** (6228/6950) | 100.00% (2023/2023) | 30.0s |
| statements | 9402 | 6882 | 6479 | **94.14%** | **92.58%** (4963/5361) | 99.67% (1516/1521) | 22.5s |

This confirms the post-parser-wave numbers: **expressions pos 89.61%,
statements pos 92.58%**. Kernel checksums invariant:
fib=832040, mandelbrot=97350000, spectral=0, fannkuch=-29539, nbody=-5902.

- **2026-11-20** full snapshot (all 28 `test/language/` dirs + 22 built-ins dirs
  + Object/Array samples; see `snapshot_2026-11-20.md`): **language/ overall
  92.93% (17178/18485), positive 90.88% (12915/14211), negative 99.74%
  (4263/4274)**; expressions 92.40% overall / pos 90.19% / neg 100.00%;
  statements 94.87% / pos 93.51% / neg 99.67%. Built-ins TOTAL 72.15%
  (7320/10145). Gate `VERDICT: OK` (newly-failing 0, kernel mismatches 0).
  Binary sha256 start `082df0d6…` → end `eac29586…` (concurrent rebuild at
  01:05:20Z; `expressions` re-run at end under the new binary, identical
  counts). Kernel checksums invariant.
