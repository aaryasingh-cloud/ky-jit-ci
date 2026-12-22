# VERDICT_ORDERING.md — P0: pending-jobs verdict ordering (2026-11-25)

## 1. Summary

The native supervisor classified **22 real engine failures as `unverified`
(`pending_jobs`)** instead of `fail`. Every one of the 22 rows in the audit
ledger has `outcome=error` — the engine had already failed — but a global
early `queued_jobs` check ran *before* the execution-error checks and
downgraded them to inconclusive.

The ordering in `native_supervisor.py::verdict()` is fixed. The 22 scenarios
now classify `fail`. The frozen assessor `trusted_verify.py` was never
involved (it contains no `pending_jobs` logic) and is unmodified.

Canonical gate remains `reports/t262_verify/STRICT_BASELINE.md`: strict
verified 95,225 / 104,193 (91.39%); the 95% gate needs ≥ 98,984 verified
passes on a complete candidate ledger. **Unverified scenarios are never
counted as passes**, and results are never summed across binaries.

## 2. The defect

The audit-dir copy (`/mnt/temp/jx-native-audit-20261125/native_supervisor.py`,
lines 15–34) checked `queued_jobs` **globally, before both the negative and
the positive evidence branches**:

```python
def verdict(r,m,mode):
    ...
    if r['unhandled_rejections']:return 'fail','unhandled_rejection'
    if r['queued_jobs']:return 'unverified','pending_jobs'      # <-- line 20: too early
    if r['phase']=='setup':return 'unverified','setup_error'
    if n:                       # negative branch
        ...
    if r['outcome']!='success':return 'fail','native_execution_error'   # never reached
    ...
    if r['async_failure']:return 'fail','async_failure'                  # never reached
```

Any scenario that ended with jobs still queued — every unfinished
async/promise test, including the ones that had already thrown — was
reported `unverified/pending_jobs`. A known failure was being hidden as
inconclusive.

## 3. The fix (current `reports/t262_verify/native_supervisor.py`, lines 15–38)

```python
def verdict(r,m,mode):
    f=set(m.get('flags',[]));n=m.get('negative') or {};phase=n.get('phase')
    if r.get('protocol')!=1 or r.get('tier')!='reference_interpreter':return 'unverified','invalid_protocol'
    if r['unsupported_host_calls']:return 'unverified','unsupported_host'
    if r['unhandled_rejections']:return 'fail','unhandled_rejection'
    if r['phase']=='setup':return 'unverified','setup_error'
    # A known unexpected runtime failure must not be downgraded to
    # inconclusive merely because jobs remain in the queue. Negative
    # tests still require matching typed evidence and a drained queue.
    if n:
        if phase=='early':phase='parse'
        if r['outcome']!='error' or r['phase']!=phase:return 'fail','wrong_phase_or_no_error'
        if r['error_evidence'] not in ('parser_result','error_object_shape'):return 'unverified','untyped_error'
        if r['error_type']!=n.get('type'):return 'fail','wrong_error_type'
        if phase!='parse' and not r['setup_completed']:return 'unverified','missing_setup'
        if r['queued_jobs']:return 'unverified','pending_jobs'
        return 'pass','native_negative_evidence'
    if r['outcome']!='success':return 'fail','native_execution_error'
    if r['async_failure']:return 'fail','async_failure'
    if r['queued_jobs']:return 'unverified','pending_jobs'
    if not (r['parse_completed'] and r['setup_completed'] and r['evaluation_completed']):return 'unverified','incomplete_evidence'
    if mode=='module' and not r['link_completed']:return 'unverified','missing_link'
    if 'async' in f and r['async_success']!=1:return 'fail','async_completion_count'
    return 'pass','native_reference_completion'
```

Ordering rules, per branch:

* **Positive branch** (a test expected to complete): a real failure is a
  failure. `outcome!='success'` → `fail/native_execution_error` and
  `async_failure` → `fail/async_failure` are decided **before**
  `queued_jobs` → `unverified/pending_jobs`. Jobs left in the queue only
  make an otherwise-clean run inconclusive; they never launder a failure.
* **Negative branch** (a test expected to throw): the `queued_jobs` check
  stays, and stays last. Negative evidence is only trustworthy once the
  queue is drained — with jobs pending, the expected error may not have
  been reached yet, so `unverified/pending_jobs` remains correct there.

## 4. Controls

`python3 native_verdict_controls.py` → **6 tests OK**, including
`test_pending_error_order`, which pins exactly this ordering (a positive
scenario with `outcome=error` and queued jobs must be `fail`, not
`unverified`).

## 5. Evidence

### 5.1 Audit ledger

`/mnt/temp/jx-native-audit-20261125/full/results.jsonl`
(SHA-256 `be92699ec85be60d576352b11b3fa5da5757452f77e6450fb493d4356d622586`,
103,352 rows) contains exactly **22 rows with `reason=pending_jobs`, and all
22 have `outcome=error`** — i.e. 100% of the pending-jobs classifications
were misclassified real failures:

* 10 files × 2 modes: `built-ins/Promise/try/avoids-wrap{,-for-subclass}.js`,
  `dynamic-import/assignment-expression/unary-expr.js`,
  `dynamic-import/import-attributes/2nd-param-evaluation-abrupt-return.js`,
  `dynamic-import/import-attributes/2nd-param-yield-expr.js`,
  `dynamic-import/returns-promise.js`
* 9 default-only `dynamic-import/syntax/valid/nested-with-expression-*.js`
* 1 module: `statements/await-using/initializer-Symbol.asyncDispose-disposed-at-end-of-imported-module.js`

### 5.2 Reconciliation of the frozen ledger

`/mnt/temp/jx-native-audit-20261125/verdict-order-reconciliation.json` —
re-scoring the frozen ledger with the fixed ordering:

| status | before | after |
|--------|--------|-------|
| pass | 98,150 | 98,150 |
| fail | 4,330 | 4,352 |
| unverified | 872 | 850 |

Transitions: `unverified→fail` 22 (reason `native_execution_error`,
`execution_repeated: false`); every other row unchanged; total 103,352
unchanged. No pass was created or destroyed — the fix only stops hiding
failures.

### 5.3 Live re-check with the current binary

Re-assessing the same 22 scenarios through the supervisor's own `assess()`
against `/mnt/temp/cargo-target/debug/jx` (2026-11-25): **22/22 → `fail`**,
0 remain `unverified` (log: `/tmp/jx-262-agents/pending22_recheck.log`). The
reason surfaces as `unexpected_exit` (nonzero process exit, caught in
`assess()` before `verdict()`) rather than `native_execution_error`
(exit 0 with error evidence, the shape of the frozen-ledger rows) — the
classification is honest under either shape. Note the shared target dir is
rebuilt by concurrent agents, so the binary hash moves during a session
(`6ea366cc…` earlier, `bdef662c…` during the re-check); the ordering fix
lives in the supervisor, not the engine, and holds across rebuilds.

## 6. Frozen assessor untouched

`trusted_verify.py` SHA-256 `020f277261ec826c68df06eb74d5121cbc2e10286a5077194646b36cff3d5984`
— identical to the SHA recorded in `STRICT_BASELINE.md`. It contains **zero**
occurrences of `pending_jobs`; the defect existed only in our supervisor.
Current supervisor/controls hashes: `native_supervisor.py`
`409c15e92c58dea66de49ab7d5ecfa18e6d1f19c17167b1542f6b6432c146289`,
`native_verdict_controls.py`
`db6e5c87cec76231f5f53bceef3bcd6d0b803e03ae0f395762ac64576c03be93`.

## 7. Ownership of the underlying engine failures

The supervisor fix changes *classification*, not engine behavior. The 22
scenarios still fail, and their root causes sit in other agents' domains
(`src/reference/**`, `src/runtime/**`, `src/vm/**`):

* per-instance `then`/`catch`/`finally` identity on promises
  (`p.then !== Promise.prototype.then`) — breaks `returns-promise.js` and
  the `nested-with-expression-*` cluster;
* generator/async abrupt-completion semantics — `2nd-param-*-yield-expr`,
  `2nd-param-evaluation-abrupt-return`, `Promise/try/avoids-wrap*`;
* imported-module `await using` disposal ordering.

They are now reported as `fail` so the release ledger cannot mistake them
for missing evidence.

## 8. Related: module-resolution error typing (Part 1)

Dynamic-import / module-resolution failures now surface as
`SyntaxError`-typed errors (`src/reference/interpreter/module_runtime.rs`
returns `SyntaxError: unresolved module specifier …`). Measured on the
34 resolution-phase negatives in `test/language/module-code/` +
`test/language/import/`: **33/34 pass** under eshost; the remainder
(`instn-resolve-empty-export.js`, which evaluates `$DONOTEVALUATE()`
instead of failing at link) is a reference-interpreter linker gap owned by
the reference agent. eshost is diagnostic only; the canonical gate is
`STRICT_BASELINE.md`.