# Next 5k compatibility round — 2026-11-24

## Verified nine-suite checkpoint

Binary: `/mnt/temp/jx-next5000-gate-20261124`
SHA256: `048891e0d20a732563aa4b976729cbb3b8fc713736273ac3e0a411dc4df50318`

| Suite | Baseline pass | New pass | Executions | Gains | Regressions | Net |
|---|---:|---:|---:|---:|---:|---:|
| Array | 3199 | 5196 | 6119 | 2023 | 26 | +1997 |
| Object | 5044 | 6024 | 6802 | 1026 | 46 | +980 |
| Iterator | 26 | 1106 | 1368 | 1080 | 0 | +1080 |
| Promise | 324 | 1192 | 1458 | 894 | 26 | +868 |
| Math | 298 | 568 | 654 | 270 | 0 | +270 |
| Set | 551 | 629 | 764 | 80 | 2 | +78 |
| Map | 217 | 319 | 405 | 102 | 0 | +102 |
| Reflect | 122 | 248 | 306 | 126 | 0 | +126 |
| Proxy | 231 | 457 | 608 | 226 | 0 | +226 |
| Total | 10012 | 15739 | 18484 | 5827 | 100 | +5727 |

Reference implementation commit: `a0c4d4b`. Subsequent lazy for-of fix: `4f37c0d` (separate pending verification). The frozen binary may include live VM edits by agent B; SHA is authoritative. No tests or harness sources were edited.

Baselines: frozen previous-round binary and saved logs in /tmp/jx-next5000-base-*.log, /tmp/jx-next5000-new-baseline.log. Object and Iterator baselines use -safe logs. New logs: /tmp/jx-next5000-gate-*.log. Exact comparison JSON: /tmp/jx-next5000-gate-stats.json.

Cross-suite checks: job sw8jc24tgu. Fixed language gate on this checkpoint: 940/1100 passing, 1 new timeout (iterator-close-non-throw-get-method-is-null.js), 0 kernel output mismatches. Lazy iteration repair committed; its separate rebuild and gate are job 22z06fj156. Release build job x1qgxilqen.

## Exact new failing executions

### Array

- `built-ins/Array/fromAsync/async-iterable-input-iteration-err.js` (default)
- `built-ins/Array/fromAsync/async-iterable-input-iteration-err.js` (strict mode)
- `built-ins/Array/fromAsync/non-iterable-input-element-access-err.js` (default)
- `built-ins/Array/fromAsync/non-iterable-input-element-access-err.js` (strict mode)
- `built-ins/Array/fromAsync/non-iterable-input-with-thenable-async-mapped-callback-err.js` (default)
- `built-ins/Array/fromAsync/non-iterable-input-with-thenable-async-mapped-callback-err.js` (strict mode)
- `built-ins/Array/fromAsync/non-iterable-input-with-thenable-element-rejects.js` (default)
- `built-ins/Array/fromAsync/non-iterable-input-with-thenable-element-rejects.js` (strict mode)
- `built-ins/Array/fromAsync/non-iterable-input-with-thenable-sync-mapped-callback-err.js` (default)
- `built-ins/Array/fromAsync/non-iterable-input-with-thenable-sync-mapped-callback-err.js` (strict mode)
- `built-ins/Array/fromAsync/non-iterable-sync-mapped-callback-err.js` (default)
- `built-ins/Array/fromAsync/non-iterable-sync-mapped-callback-err.js` (strict mode)
- `built-ins/Array/fromAsync/non-iterable-with-thenable-then-method-err.js` (default)
- `built-ins/Array/fromAsync/non-iterable-with-thenable-then-method-err.js` (strict mode)
- `built-ins/Array/fromAsync/returned-promise-resolves-to-array.js` (default)
- `built-ins/Array/fromAsync/returned-promise-resolves-to-array.js` (strict mode)
- `built-ins/Array/fromAsync/sync-iterable-with-rejecting-thenable-closes.js` (default)
- `built-ins/Array/fromAsync/sync-iterable-with-rejecting-thenable-closes.js` (strict mode)
- `built-ins/Array/fromAsync/sync-iterable-with-rejecting-thenable-rejects.js` (default)
- `built-ins/Array/fromAsync/sync-iterable-with-rejecting-thenable-rejects.js` (strict mode)
- `built-ins/Array/fromAsync/sync-iterable-with-thenable-async-mapped-callback-err.js` (default)
- `built-ins/Array/fromAsync/sync-iterable-with-thenable-async-mapped-callback-err.js` (strict mode)
- `built-ins/Array/fromAsync/sync-iterable-with-thenable-sync-mapped-callback-err.js` (default)
- `built-ins/Array/fromAsync/sync-iterable-with-thenable-sync-mapped-callback-err.js` (strict mode)
- `built-ins/Array/fromAsync/sync-iterable-with-thenable-then-method-err.js` (default)
- `built-ins/Array/fromAsync/sync-iterable-with-thenable-then-method-err.js` (strict mode)

### Object

- `built-ins/Object/create/15.2.3.5-4-267.js` (default)
- `built-ins/Object/create/15.2.3.5-4-267.js` (strict mode)
- `built-ins/Object/create/properties-arg-to-object-bigint.js` (default)
- `built-ins/Object/create/properties-arg-to-object-bigint.js` (strict mode)
- `built-ins/Object/create/properties-arg-to-object.js` (default)
- `built-ins/Object/create/properties-arg-to-object.js` (strict mode)
- `built-ins/Object/defineProperties/15.2.3.7-5-a-14.js` (default)
- `built-ins/Object/defineProperties/15.2.3.7-5-a-14.js` (strict mode)
- `built-ins/Object/defineProperties/15.2.3.7-5-b-227.js` (default)
- `built-ins/Object/defineProperties/15.2.3.7-5-b-227.js` (strict mode)
- `built-ins/Object/defineProperties/15.2.3.7-5-b-246.js` (default)
- `built-ins/Object/defineProperties/15.2.3.7-5-b-246.js` (strict mode)
- `built-ins/Object/defineProperties/15.2.3.7-6-a-231.js` (default)
- `built-ins/Object/defineProperties/15.2.3.7-6-a-231.js` (strict mode)
- `built-ins/Object/defineProperties/15.2.3.7-6-a-288.js` (default)
- `built-ins/Object/defineProperties/15.2.3.7-6-a-288.js` (strict mode)
- `built-ins/Object/defineProperties/15.2.3.7-6-a-289.js` (default)
- `built-ins/Object/defineProperties/15.2.3.7-6-a-289.js` (strict mode)
- `built-ins/Object/defineProperty/15.2.3.6-3-236.js` (default)
- `built-ins/Object/defineProperty/15.2.3.6-3-236.js` (strict mode)
- `built-ins/Object/defineProperty/15.2.3.6-4-242.js` (default)
- `built-ins/Object/defineProperty/15.2.3.6-4-242.js` (strict mode)
- `built-ins/Object/defineProperty/15.2.3.6-4-299-1.js` (default)
- `built-ins/Object/defineProperty/15.2.3.6-4-299-1.js` (strict mode)
- `built-ins/Object/defineProperty/15.2.3.6-4-299.js` (default)
- `built-ins/Object/defineProperty/15.2.3.6-4-299.js` (strict mode)
- `built-ins/Object/defineProperty/15.2.3.6-4-300-1.js` (default)
- `built-ins/Object/defineProperty/15.2.3.6-4-300-1.js` (strict mode)
- `built-ins/Object/defineProperty/15.2.3.6-4-300.js` (default)
- `built-ins/Object/defineProperty/15.2.3.6-4-300.js` (strict mode)
- `built-ins/Object/defineProperty/15.2.3.6-4-417.js` (default)
- `built-ins/Object/defineProperty/15.2.3.6-4-417.js` (strict mode)
- `built-ins/Object/defineProperty/15.2.3.6-4-593.js` (default)
- `built-ins/Object/defineProperty/15.2.3.6-4-593.js` (strict mode)
- `built-ins/Object/freeze/15.2.3.9-2-d-1.js` (default)
- `built-ins/Object/freeze/15.2.3.9-2-d-1.js` (strict mode)
- `built-ins/Object/fromEntries/uses-define-semantics.js` (default)
- `built-ins/Object/fromEntries/uses-define-semantics.js` (strict mode)
- `built-ins/Object/getOwnPropertyDescriptors/primitive-symbols.js` (default)
- `built-ins/Object/getOwnPropertyDescriptors/primitive-symbols.js` (strict mode)
- `built-ins/Object/getOwnPropertyNames/non-object-argument-valid.js` (default)
- `built-ins/Object/getOwnPropertyNames/non-object-argument-valid.js` (strict mode)
- `built-ins/Object/getOwnPropertySymbols/non-object-argument-valid.js` (default)
- `built-ins/Object/getOwnPropertySymbols/non-object-argument-valid.js` (strict mode)
- `built-ins/Object/seal/object-seal-o-is-a-function-object.js` (default)
- `built-ins/Object/seal/object-seal-o-is-a-function-object.js` (strict mode)

### Promise

- `built-ins/Promise/Symbol.species/return-value.js` (default)
- `built-ins/Promise/Symbol.species/return-value.js` (strict mode)
- `built-ins/Promise/allKeyed/arg-not-object-reject-bigint.js` (default)
- `built-ins/Promise/allKeyed/arg-not-object-reject-bigint.js` (strict mode)
- `built-ins/Promise/allKeyed/arg-not-object-reject.js` (default)
- `built-ins/Promise/allKeyed/arg-not-object-reject.js` (strict mode)
- `built-ins/Promise/allKeyed/ctx-ctor-constructed.js` (default)
- `built-ins/Promise/allKeyed/ctx-ctor-constructed.js` (strict mode)
- `built-ins/Promise/allKeyed/invoke-then-not-callable-reject.js` (default)
- `built-ins/Promise/allKeyed/invoke-then-not-callable-reject.js` (strict mode)
- `built-ins/Promise/allKeyed/resolve-missing-reject-with-typeerror.js` (default)
- `built-ins/Promise/allKeyed/resolve-missing-reject-with-typeerror.js` (strict mode)
- `built-ins/Promise/allKeyed/resolve-not-callable-reject-with-typeerror.js` (default)
- `built-ins/Promise/allKeyed/resolve-not-callable-reject-with-typeerror.js` (strict mode)
- `built-ins/Promise/allSettledKeyed/arg-not-object-reject-bigint.js` (default)
- `built-ins/Promise/allSettledKeyed/arg-not-object-reject-bigint.js` (strict mode)
- `built-ins/Promise/allSettledKeyed/arg-not-object-reject.js` (default)
- `built-ins/Promise/allSettledKeyed/arg-not-object-reject.js` (strict mode)
- `built-ins/Promise/allSettledKeyed/ctx-ctor-constructed.js` (default)
- `built-ins/Promise/allSettledKeyed/ctx-ctor-constructed.js` (strict mode)
- `built-ins/Promise/allSettledKeyed/invoke-then-not-callable-reject.js` (default)
- `built-ins/Promise/allSettledKeyed/invoke-then-not-callable-reject.js` (strict mode)
- `built-ins/Promise/allSettledKeyed/resolve-missing-reject-with-typeerror.js` (default)
- `built-ins/Promise/allSettledKeyed/resolve-missing-reject-with-typeerror.js` (strict mode)
- `built-ins/Promise/allSettledKeyed/resolve-not-callable-reject-with-typeerror.js` (default)
- `built-ins/Promise/allSettledKeyed/resolve-not-callable-reject-with-typeerror.js` (strict mode)

### Set

- `built-ins/Set/prototype/forEach/this-arg-explicit-cannot-override-lexical-this-arrow.js` (default)
- `built-ins/Set/prototype/forEach/this-arg-explicit-cannot-override-lexical-this-arrow.js` (strict mode)

