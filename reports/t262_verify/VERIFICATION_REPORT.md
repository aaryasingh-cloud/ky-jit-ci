# JX-IR test262 scoreboard — verification report (2026-11-17)

## 0. Reproducibility statement (requirement 7 — read first)

**The previously reported 65.12% language/ result is NOT byte-exactly reproducible in this
environment, for two independent reasons:**

1. **The original runner scripts are gone.** They lived in `/tmp/opencode/` (`t262_run.py`,
   `t262_parse.py`, `t262_regress.py`, `t262_audit.py`); `/tmp` was wiped between sessions and a
   filesystem-wide `find` locates no copies. The methodology is preserved in prose in
   `/tmp/opencode/t262_metrics.md`.
2. **The specified executable was overwritten.** `/mnt/sharedata/cargo-target/release/jx`
   had SHA-256 `0455d3494dc86368e3e8a044e695374be1a7a889d34f878e16071bcd34f364c5` (the required
   hash — **verified present and matching at 12:39 UTC**, and it ran) but the path was rebuilt
   externally afterwards: `203d1e0c…` at 13:44, `7d06e5c1…` at 14:33. No file under `/mnt` with the
   required hash survives (searched). All results below were measured against the binary that
   was at the specified path during the run, hash recorded at start and end.

Per the instructions, nothing below is labeled an "exact rerun". It is a **reconstruction of the
documented original method** (same test selection, frontmatter handling, skip rules, prelude-v2
design, scoring rules, 24 workers / 10 s timeout), saved in this directory so it is itself
reproducible. No JX source was modified and no build was performed during verification
(requirement 6) — only the pre-existing binary was executed.

## 1. Runner script and exact commands (requirement 1)

- Runner (reconstruction): `reports/t262_verify/t262_verify_run.py`
  (original was `/tmp/opencode/t262_run.py`, deleted; original invocation form:
  `python3 /tmp/opencode/t262_run.py --dir <dir>`).
- Scoreboard driver: `reports/t262_verify/run_scoreboard2.py`.
- Exact commands used for this verification:

```bash
JX=/mnt/sharedata/cargo-target/release/jx
T262=/home/kumarr/extraction/dataset/test262
cd /home/azureuser/dataset/data/ky-jit/ir/reports/t262_verify   # == /home/kumarr/extraction/dataset/... (same mount, verified by device:inode)
sha256sum $JX                                   # recorded at start and end of the run
python3 run_scoreboard2.py > scoreboard_stdout2.txt 2>&1   # full sweep + --check + kernels + audit
# parse-only spot check:
python3 - <<'EOF' ... EOF                      # jx --parse-only on all expressions files
```

- Executable used: `/mnt/sharedata/cargo-target/release/jx`,
  SHA-256 at start = at end = `7d06e5c1362408d7c6065bb5df5deee4e802be76b98f61ecfc3e076c14e7c1c3`
  (stable during the run; **does not match** the required `0455d349…` — see §0).
- test262: `/home/kumarr/extraction/dataset/test262` — verified identical (same device:inode) to
  `/home/azureuser/dataset/test262`; 11,218 files under `test/language/expressions`.

## 2–3. Rerun scoreboard — actual counts (requirement 2, 3)

Binary `7d06e5c1…`, test262 `/home/kumarr/extraction/dataset/test262`, run 2026-11-17 20:43–20:44 UTC.
Machine-readable: `scoreboard_results.json`; full log: `scoreboard_log2.txt`.

### language/ TOTAL (28 dirs)

| metric | count | % |
|---|---|---|
| total test files | 24,115 | — |
| skipped (flags module/async/raw) | 5,630 | — |
| run | 18,485 | — |
| **passed** | **12,548** | **67.88% overall** |
| positive run / passed | 14,211 / 8,286 | **58.31% positive** |
| negative run / passed | 4,274 / 4,262 | 99.72% negative |

### headline dirs

| dir | total | run | passed | overall% | positive passed/run | pos% | neg% |
|---|---|---|---|---|---|---|---|
| expressions | 11,218 | 8,973 | 6,230 | 69.43% | 4,207/6,950 | **60.53%** | 100.00% |
| statements | 9,402 | 6,882 | 4,340 | 63.06% | 2,824/5,361 | **52.68%** | 99.67% |
| eval-code | 347 | 295 | 84 | 28.47% | 84/292 | 28.77% | 0% (no negatives) |
| arguments-object | 263 | 203 | 184 | 90.64% | 183/202 | **90.59%** | 100% |
| literals | 536 | 536 | 452 | 84.33% | 131/215 | 60.93% | 100% |
| types | 113 | 113 | 82 | 72.57% | 71/102 | 69.61% | 100% |
| asi | 102 | 102 | 90 | 88.24% | 55/67 | 82.09% | 100% |
| block-scope | 145 | 145 | 137 | 94.48% | 35/43 | 81.40% | 100% |

(full 28-dir table in `scoreboard_log2.txt` / `scoreboard_results.json`)

### parse / check metrics (expressions)

- `--parse-only`: **10,410 / 11,218 = 92.80%** (remaining 808 = negative tests + proposal syntax, by design).
- `--check`: 6,230/11,218 = 55.54% — **note:** on this release build `--check` also executes
  (verified: a try/throw test prints its output and exits 0 under `--check`), so it is identical
  to run mode here; the parse+lower-only `--check` metric (18.71% on the debug binary) is not
  produced by this binary.

### kernels (release binary, best-of-3, whole process) — all checksums OK

| kernel | checksum | expected | jx s | node s | jx/node |
|---|---|---|---|---|---|
| fib | 832040 | 832040 ✓ | 0.012 | 0.030 | 0.394 |
| mandelbrot | 97350000 | 97350000 ✓ | 0.304 | 0.334 | 0.910 |
| spectral | 0 | 0 ✓ | 0.015 | 0.040 | 0.386 |
| fannkuch | -29539 | -29539 ✓ | 0.045 | 0.037 | 1.234 |
| nbody | -5902 | -5902 ✓ | 0.029 | 0.039 | 0.749 |

### false-pass audit (node v22.23.5 as oracle, identical harness source)

600 sampled passing positive tests (seed 42, expressions+statements): **false-pass = 11 (1.83%)**,
reverse (node passes, jx fails) = 0. (Previously reported: 1.9% on the debug binary.)

### comparison with previously reported numbers (debug binary, original scripts)

| metric | previously reported | this verification (release binary `7d06e5c1…`, reconstructed harness) |
|---|---|---|
| language/ overall | 65.12% | 67.88% (12,548/18,485) |
| language/ positive | 54.71% (7,775/14,211) | 58.31% (8,286/14,211) |
| expressions positive | 57.34% | 60.53% (4,207/6,950) |
| statements positive | 49.11% | 52.68% (2,824/5,361) |
| eval-code positive | 65.07% | 28.77% (84/292) — this release build predates the eval work |
| arguments-object positive | 74.26% | 90.59% (183/202) |
| --check (parse+lower) | 18.71% | n/a on this binary (--check executes here); --parse-only 92.80% |
| gate (1096-sample) | 83.30% VERDICT: OK | not reproducible (sample list deleted with /tmp); kernels re-verified directly: 5/5 OK |
| false-pass | 1.9% | 1.83% (11/600) |
| benchmarks jx/node | fib 0.29, mandelbrot 0.92, spectral 0.51, fannkuch 1.20, nbody 1.04 | 0.394 / 0.910 / 0.386 / 1.234 / 0.749 (release binary, best-of-3) |

Differences are expected and explained by §0: different binary build and a reconstructed
(though method-faithful) prelude. Denominators (24,115 / 11,218 / 14,211 positive) match exactly.

## 4. Classification rules (requirement 4)

Per test file under the directory (all `*.js`, sorted):

1. Parse YAML frontmatter (`/*--- … ---*/`): `negative:`, `flags:`, `includes:`, `defines:`.
2. **skip-module**: `flags` contains `module`, `async`, or `raw` → excluded from the run
   denominator (counted separately as skipped).
3. Run source = minimal prelude (v2 design: `assert` as an object with spec-faithful
   `sameValue` (SameValue: NaN, ±0 via 1/x), `throws` (real try/catch, constructor checked by
   name/message since cross-frame throws wrap), `doesNotThrow`, `compareArray`, `deepEqual`,
   `fail`; failure channel = referencing free variable `__t262_assertion_failed__` → exit 1;
   source rewrites: bare `assert(` → `assert._(`, `new Test262Error(` → `__t262_mkerr(`;
   native Error ctors; global shims NaN/Infinity/isNaN/isFinite/$ERROR/$DONOTEVALUATE/$DONE) +
   `includes:` files from `test262/harness/` (known-unloadable ones stubbed) + test body.
4. Execute `jx <file>` (10 s timeout, 24 workers). Scoring:
   - **positive test PASSES iff exit code == 0** (any nonzero = fail: parse error, lowering
     refusal without successful interpreter fallback, runtime trap, assertion failure,
     signal, timeout);
   - **negative test PASSES iff exit code != 0** (any error counts, incl. parse errors —
     correct for `phase: parse`/`early` negatives).
5. Failure categories: `signal` (rc<0), `timeout`, `panic` (rc=101), `parse` (stderr matches
   `jx: L:C:`), `fallback` (stderr contains `fallback:` — SSA lowering refused; the driver
   re-runs on the generic interpreter, so a fallback message means *both* paths failed),
   `assert-fail` (assertion failed = wrong answer), `runtime` (other nonzero), `harness`,
   `negative-no-error`, `skip-module`.
6. **Compiler fallbacks** are thus *not* failures by themselves: `jx` runs the compiled path
   and falls back to the tree-walking interpreter on refusal; only if both fail is the test
   counted failed (category `fallback`/`runtime` with the unmasked `ssa: … | interpreter: …`
   message on current builds).
7. **Harness errors / unsupported features**: tests needing the full test262 harness
   (`sta.js`/`assert.js` load-time features jx lacks) or module/async flags are either
   stubbed or skipped as `skip-module`; they never count as engine passes.

## 5. Artifacts (requirement 5)

All under `data/ky-jit/ir/reports/t262_verify/` (same mount as
`/home/kumarr/extraction/dataset/data/ky-jit/ir/reports/t262_verify/`):

- `t262_verify_run.py` — runner (reconstruction of the deleted original)
- `run_scoreboard2.py` — scoreboard driver; `run_scoreboard.py` — first (buggy-timing) driver
- `scoreboard_results.json` — machine-readable results (all dirs + kernels + audit)
- `scoreboard_log2.txt`, `scoreboard_stdout2.txt` — full logs
- `v2_run_<dir>_result.json` / `_failed.txt` / `_failures.txt` — per-directory results
- `v2_check_expressions_*`, `sanity_expressions_*` — check-mode and sanity outputs
- `VERIFICATION_REPORT.md` — this file
