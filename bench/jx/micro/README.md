# `bench/jx/micro` — real-world pattern microbenchmarks

Purpose: cover the JS patterns the kernel benchmarks (`fib`, `mandelbrot`, `spectral`,
`fannkuch`, `nbody`) and `bench/richards_small.js` / `bench/strings.js` do **not**
exercise, so the bottleneck queue is driven by ordinary program shapes as well as
numeric kernels.

Each file is self-contained, deterministic, prints **one integer checksum** to stdout,
and works unchanged under `jx` (all tiers) and `node`. `print` is used when present,
otherwise `console.log`.

```bash
J=/mnt/sharedata/kyjit-ci-artifacts/<commit>/jx   # CI artifact (sha256-checked)
for f in bench/jx/micro/*.js; do
  taskset -c 5 $J "$f"                      # default tier
  taskset -c 5 $J --tier=vm-only "$f"       # bytecode VM only
  taskset -c 5 node "$f"                    # oracle
done
```

All 13 files print the same checksum on `jx` default, `jx --tier=vm-only` and
`node v22.24.0` (verified 2026-12-23, artifact `0f0bd3c4`, sha256 `c81bd52f…`).

## Patterns and nominal op counts

| File | Pattern | Sizing | Nominal "op" for ns/op |
|---|---|---|---|
| `async_chain.js` | `async`/`await` chains + `Promise.all` fan-out | 1000 chains × 24 awaits, 1500-way fan-out | 1 await |
| `generators.js` | generator producer/consumer pipelines (`for..of`) | 700 rounds × 300 elements × 3 stages | 1 yield/step |
| `classes.js` | many instances, methods, getters, `super`, private `#field` | 300 instances × 1800 uses | 1 method/getter call |
| `mapset.js` | `Map`/`Set` build + lookup + iterate + delete | 12 rounds × 4000 inserts/iterations | 1 map/set element op |
| `strings.js` | `split`/`join`/`replace`/`indexOf`/`slice`/`charAt`, template literals | 3000 rounds × ~9 ops | 1 string op |
| `json.js` | `JSON.stringify` + `JSON.parse` round-trip | 1500 rounds × 40 items | 1 item round-trip |
| `array_hof.js` | `map`/`filter`/`reduce`/`sort`/`flat` | 30 rounds × 2000 elements | 1 element visit |
| `closures.js` | many closures created and called, captured-env mutation | 400 pipelines × 60 calls + 2000 closures | 1 closure call |
| `typed_arrays.js` | `Float64Array`/`Int32Array` write + read/reduce | 4 rounds × 1000 elements × 4 sweeps | 1 element access |
| `destructure_spread.js` | object destructuring, rest, object/array spread | 8000 rounds × ~12 ops | 1 destructure/spread |
| `regex.js` | `test`/`match`/`replace`/`exec` (global regex) | 2000 rounds × 6 regex calls | 1 regex call |
| `trycatch.js` | `throw`+`catch`+`finally` in loops | 3000 rounds × 20 throws | 1 throw/catch |
| `recursion_tree.js` | recursive binary-tree build + 3 recursive walks | 40 rounds × depth 12 (4095 nodes) | 1 node visit |

## Notes

- `typed_arrays.js` is sized so the **default tier** finishes in ~2 s. On the default
  tier every element access is far more expensive than in `--tier=vm-only`, so a
  node-sized workload (e.g. 3.2 M element ops) does not finish in a minute — see the
  bottleneck queue entry for that pattern.
- A script whose **last expression statement** evaluates to a Promise makes the `jx`
  driver print the pending/settled Promise representation after the script output
  (`{ state: 'fulfilled', value: undefined }`); `node` prints nothing. `async_chain.js`
  therefore ends with `void 0;`. Parse the first integer line, not the last line.
- Iteration counts are the same for every engine so the checksums are comparable.
