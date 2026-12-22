# bench/spp — the SPP/UDDP deliverable

The benchmark table of **SIMD + threaded speedups vs Node.js** for the
SPP/UDDP engine, plus the evidence that the vector instructions are really in
the binary.

```bash
python3 bench/spp/run.py                 # the full deliverable (~30-40 min)
python3 bench/spp/run.py --fast          # the valid rows only (~10 min)
python3 bench/spp/run.py --no-proof      # skip the objdump evidence
python3 bench/spp/run.py --reps 15       # more samples per cell
python3 bench/spp/run.py --jx /path/to/jx
python3 bench/spp/run.py --sweep         # + the compile-cost scaling table
```

`RESULTS.md` is rewritten by every run. Every JS source is *generated* into
`bench/spp/src/` at the start of a run (one file per workload, plus the
`.node.js` twin node runs, plus the `.lit.js` literals-only probe and the
`.dec.js` decomposition variants); the small ones are left in the tree for
inspection and the multi-megabyte ones are deleted afterwards, since the
harness regenerates them on demand. `bench/spp/.measure-cache.json` caches
completed cells against the jx binary's md5, so a re-run against the same
binary takes seconds instead of half an hour — delete it to force a full
re-measurement.

## The cells

| cell | command | what it is |
|---|---|---|
| `jx-on` | `jx prog.js` | the driver with the SPP bridge enabled: certified-Doall loops are cloned out-of-line, element-wise maps are emitted as a packed vector loop, and the clone is split across the host's threads by `jxrt_parallel_for` |
| `jx-off` | `JX_SPP_OFF=1 jx prog.js` | the **same binary** with the bridge off — no loop is recognised, so every loop is emitted exactly as the scalar backend always did. The honest A/B |
| `node` | `node prog.node.js` | node v22 (V8) on the **identical** source, with a `print` → `console.log` shim prepended and nothing else changed |

## The workloads

| workload | shape | why it is here |
|---|---|---|
| `map4/N` | `d[i]=a[i]*b[i]+c[i]` over four f64 arrays | the Task-3 shape — the SIMD + threaded path |
| `refused-iv/N` | `a[i]=a[i]+i` | the stored value consumes the induction variable, so the *vectorizer* refuses it (the bridge still clones and threads it, scalar) |
| `refused-carried/N` | `a[i]=a[i-1]+1` | a carried dependence, so the *bridge* refuses it: no plan exists and the emitted code is byte-identical bridge-on vs bridge-off |
| `map2d/C` | `a[i*C+j]=b[i*C+j]+c[i*C+j]` | the depth-2 nest — today no plan exists for a nest, so this is the depth-2 scalar baseline row |
| `startup` | `print(1);` | the process-entry baseline for both engines |

## Methodology

Whole-process wall clock (`time.perf_counter()` around `subprocess.run`),
because the jx driver has no in-program clock and this is the honest pairing
against node, which is timed the same way. N measured reps + 1 discarded
warm-up per cell, **interleaved cell-by-cell** so a load spike on this shared
host lands on every cell rather than on whichever ran first. min / median /
max / stdev per cell, the 1-minute load average read from `/proc/loadavg` at
every rep, and the md5 of the jx binary at every rep (concurrent agents
rebuild it; a cell that spans a rebuild is visible in the table).

Checksums must agree across all three cells. A cell that disagrees is a
correctness failure: its wall clock is meaningless and is **not** credited as
a speed comparison. Those rows are still measured and reported, marked
INVALID, because "here is where the compiler is wrong" is a result.

## Why the table reads ~1.00x, and why that is the honest answer

The AOT compile is **quadratic** in the number of array-literal elements
(measured: ~2.3e-9 s per element-squared). The loop is linear in N. So
loop-time / compile-time falls as 1/N, and at every N the compile is 3-5
orders of magnitude larger than the loop it accelerates. `jx-on/jx-off` reads
~1.00x on every valid row not because the vector loop is not faster — the
objdump section proves it is emitted — but because both cells pay the same
multi-second compile and the loop is a rounding error inside it.

`RESULTS.md` spells this out with the measured numbers, together with the two
correctness findings that bound the table (the Task-3 map is wrong above
N=8190; the depth-2 nest traps above ~11k elements per array) and the
requested rows that therefore cannot be run.
