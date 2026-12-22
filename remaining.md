# JX-IR — Remaining Work & Performance Audit

_Updated 2026-10-26. Source of truth for architecture: `Readme.md`. This file tracks what is done, what is left, and where the speed gaps are._

---

## 0. SPP bridge overhead: FIXED (2026-10-26) — bridge ON == bridge OFF

The §1 root cause below is closed. Three fixes landed in `src/spp_bridge.rs`, all measured:

### The fixes

1. **Cheap pre-filter** (`spp_bridge.rs`, the pre-filter section): before `verdict_for` wakes
   the m0 Presburger decider, a microsecond arithmetic pass over the affine forms the
   recognizer already extracted decides the obvious shapes — and only those it can PROVE:
   - **FAST-SEQUENTIAL**: a same-base pair (or lone write) that provably touches the same
     element from two different iterations (the odometer `a[i]=a[i-1]`, overlapping windows,
     constant-vs-affine hits). Pure i128 arithmetic over `(coeff, offset)` + trip count.
   - **FAST-DOALL**: every same-base pair provably iteration-disjoint (injective index map,
     or colliding distance provably exceeds the trip count, or at most one iteration).
     Distinct base names are distinct fresh `AllocArray` sites and cannot alias.
   - **NEEDS_UDDP**: everything else — verbatim the old path.
   Soundness rule: a fast `Doall` requires a positive proof of disjointness; anything
   undecidable locally wakes UDDP. `LoopVerdict.basis` records which path decided
   (`"uddp"` / `"prefilter:…"`); `JX_SPP_NO_PREFILTER=1` disables the fast paths for
   differential testing. The differential test (`the_prefilter_never_disagrees_with_uddp`)
   runs every covered shape both ways and asserts the pre-filter never disagrees with UDDP
   in either dangerous direction.
2. **Verdict cache**: UDDP verdicts keyed by m0's own `Loop::hash` (SHA256 over the artifact
   IR's canonical JSON — the same identity the certificate system uses). The same structural
   signature never pays for the solver twice; `m0_loop` is rebuilt per site (cheap), the
   decision (kind, sound_kinds, certs) is cached. `JX_SPP_CACHE_HITS=1` prints hits/misses.
   Measured proof: the identical ambiguous loop in two functions — first `cache miss`
   (UDDP proves), second `cache hit` (never re-proved), answer matching node.
3. **Graph-analysis quadratic churn** (the real 336ms): profiling (`perf record`) showed the
   remaining cost was never the solver on fannkuch's loops — it was the recognition
   machinery: `in_edges` cloned an argument vector per block per query (O(B²) allocs inside
   the affine resolvers' per-value walks), `iv_values`' fixpoint re-scanned every block pair
   per round with a SipHash probe per pair, `dominators` re-scanned all blocks per round, and
   the CFG analysis was computed **four times per function** (`back_edges` internally ran
   `dominators`, then callers ran it again — twice per arm, plus once per depth-2 plan in
   `flat_plan_for`). Fixed: `in_edges` matches terminators in place (clone only on match),
   `iv_values`/`dominators` precompute their edge lists once, and `analyse_function`
   computes index/back-edges/headers/dominators **once**, shared by both arms and the plan
   synthesis (`recognise`, `back_edges`, `plan_for2`, `flat_plan_for` now take them as
   parameters).

### The proof (whole-process, median of 5, load 3.3, identical checksums ON vs OFF)

| Kernel | bridge ON | bridge OFF | before (ON) | checksum (ON == OFF) |
|---|---:|---:|---:|---|
| fannkuch | **0.04s** | 0.04s | 0.42s (§1: 410ms) | -29539 |
| spectral | **0.03s** | 0.03s | 41ms (1.4x) | 0 |
| nbody | **0.04s** | 0.03s | 239ms (6.5x) | -5902 |
| mandelbrot | **0.23s** | 0.23s | 225ms (~1x, no arrays) | 97350000 |
| fib | **0.00s** | 0.00s | — | 832040 |

**Bridge ON is no longer slower than bridge OFF on any kernel.** The per-loop verdict cost
is microseconds (fast paths) or one solver run per distinct structural signature (cache).
`JX_SPP_CACHE_HITS=1` on fannkuch shows **zero** decider invocations — every recognized
loop is decided by the pre-filter's local arithmetic.

### The soundness bug the differential test caught (fixed same session)

`for (i<2) { for (j<2) { a[i+j] = b[i+j]; } }` — the write `a[i+j]` names `a[1]` from BOTH
`(0,1)` and `(1,0)`: a WAW self-collision. UDDP decides access **pairs** and never pairs an
access with itself, so it classified the nest `Doall` — a parallel plan would have raced.
The pre-filter's injectivity check caught it (said `Sequential`), the differential test
flagged the disagreement, and the depth-2 recognizer now **refuses non-injective write
forms outright** (`form2_injective` — the same blind-spot refusal the depth-1 recognizer
makes for constant-index writes, generalized to the 2-D box via the difference-lattice
generator `(cj*i_step/g, -ci*o_step/g)`). Pinned by
`spp_bridge::probe::the_prefilter_never_disagrees_with_uddp`.

### Residual (honest)

- The **first** recognized loop in a process pays a one-time `HardwareModel::detect()`
  (~25–50ms: the in-process STREAM bandwidth probe + sync-cost measurement, both inside
  frozen `spp::layer3` — the catalog itself only reads cores/SIMD width; the bandwidth
  field is read by nothing in jx-ir). Once per process, amortized by any real program;
  visible only on tiny synthetic programs (a 4-element map: ON 0.08s vs OFF 0.02s).
  Fixing it means making the two timing probes lazy inside `spp::layer3::detect` — a
  frozen-code change, deliberately not made.
- `JX_SPP_NO_PREFILTER=1` (the differential-testing escape hatch) still trusts UDDP's
  pair-based analysis — i.e. it re-opens the self-pair blind spot for shapes the
  recognizer does not refuse. Test-only; the default path is the sound one.

---

## 1. Performance vs V8 (the North Star)

Measured whole-process, node v22.23.3 (V8 12.4) running the **identical** `bench/jx/` ports (apples-to-apples), N=15. `raw` = jx/node-port (lower = jx faster).

| Kernel | jx (ms) | node-port (ms) | raw | vs gcc -O2 | Verdict |
|---|---:|---:|---:|---:|---|
| mandelbrot | 210.8 | 226.9 | **0.93x** | 1.04x slower | 🟢 at V8 parity; gcc axis MET |
| fannkuch | 329.0 | 30.0 | **10.95x SLOWER** | 1.74x slower | 🔴 **worst — array-heavy** |
| spectral | 40.9 | 30.2 | **1.35x slower** | 3.83x slower | 🟡 array-heavy |
| nbody | 243.1 | 30.2 | checksum mismatch | 1.80x slower | ⚠️ cell invalid (int `/` truncation) |
| fib | 6.4 | 30.4 | 0.21x faster | n/a | 🟢 startup win (1/20th work) |
| delta-blue / richards / strings | — | — | no jx port | — | ⚪ not ported |

**Contract targets (Readme 0.3):** monomorphic numeric **2–5x faster than V8**. jx is at ~parity on pure numeric (mandelbrot) and **far behind on array-heavy kernels**. Cold start is a genuine win (jx ~1 ms vs node ~17 ms).

### The weakness, localized
- **mandelbrot** (pure float arithmetic, no arrays) is at V8 parity → the scalar/float codegen is fine.
- **fannkuch / spectral / nbody** (array element load/store in tight loops) are 1.35x–11x behind.

### 🔴 ROOT CAUSE FOUND (2026-10-25): the SPP bridge, not the codegen
Measured with `JX_SPP_OFF=1` (bridge disabled) vs default (bridge on):

| Kernel | bridge ON | bridge OFF | bridge overhead |
|---|---:|---:|---:|
| mandelbrot | 225ms | 222ms | ~0 (no arrays) |
| spectral | 41ms | 30ms | 1.4x |
| nbody | 239ms | **37ms** | **6.5x** |
| fannkuch | 410ms | **54ms** | **7.5x** |

**Without the bridge, jx is at/near V8 parity on every array kernel** (fannkuch 54ms vs node 28ms = 1.9x, nbody 37 vs 30 = 1.2x, spectral 30 vs 29 = parity). The "11x slower" was entirely the bridge.

The cost is **`spp_bridge::verdict_for` → `certify` (UDDP in-process) run per loop** — ~336ms of *compile-time* analysis for fannkuch. Confounded neither synthesis nor dispatch: skipping all plans (`JX_SPP_MIN_TRIP=huge`) is still 338ms; only `JX_SPP_OFF` (analysis never runs) drops to 47ms. A trivial program is 30ms either way, so it's UDDP spinning on fannkuch's specific loop structures, not per-compile fixed cost.

### Fixes applied (backend, this session)
1. **Workload gate** in `install_parallel_plans`: don't synthesize a parallel body for a loop whose trip count `< JX_SPP_MIN_TRIP` (default 1024). Saves ~74ms on fannkuch (skips synthesizing the small plans). Correct, but cannot remove the analysis cost.
2. **Callee-saved registers** (rbx, r12–r15) added to the allocator pool (7→12 GPRs); frame shrank 12.5 KB→6.9 KB on fannkuch. Correct + validated (fixed a latent 7+param stack-offset bug), but fannkuch's bottleneck was never register pressure.

### What actually closes the gap (SPP engine) — **CLOSED 2026-10-26, see §0**
- ~~Make `certify`/UDDP fast, or add a cheap pre-filter~~ **DONE**: the pre-filter +
  verdict cache + graph-analysis fixes landed (§0); bridge ON == bridge OFF on every
  kernel, checksums identical, zero decider invocations on fannkuch.
- ~~Until then, the bridge is a net loss on small-loop kernels; `JX_SPP_OFF=1` is the
  performant configuration.~~ **REVERSED**: the bridge now costs ~nothing at compile time
  and licenses the SIMD/threaded emission where UDDP certifies Doall.

### Secondary codegen notes (not the current bottleneck)
- Bounds check reloads array length from the header `[rcx+4]` per access.
- nbody checksum mismatch (integer `/` truncates toward zero) keeps its node cell invalid.

### BCE progress (Readme 6.1, pass 10) — wired in; cross-block + IV-range done; loop-length remaining
- **Wired into `X86Codegen`**: `compile()` runs `opt::bce::redundant_bounds_guards`, the emitter skips a `GuardBounds` whose trap is proven redundant (`JX_BCE=1` prints the count). All checksums unchanged.
- **Cross-block array-length resolution** + tested: an `ArrayLength` of an array that is a *block parameter* is traced back through the CFG edges to the `AllocArray(ConstInt n)` that defined it; a merge of two different lengths is refused (soundness).
- **Induction-variable range analysis** + tested: a guard whose index *is* the loop IV (matched across the loop's edges) uses the counted range `[init, bound-1]` when init and bound both resolve to constants. Soundness case (IV can reach the length) keeps the guard.
- **Still does not fire on fannkuch**: the guard's *length* is `ArrayLength` of an array that is a loop-body **parameter**, and the cross-block trace follows the back edge and loops. Discharging needs **back-edge loop-invariance**: prove the array is not rebound in the loop, then read its length off the entry edge. That is the last BCE step; it is correctness-critical (a wrong discharge is an out-of-bounds access), so it must only fire when the array is provably loop-invariant.

---

## 2. Feature audit vs Readme (done / left)

### Done
- Frontend (lexer/parser), closed-world verification, AST→SSA lowering (multi-pass fixpoint).
- Type lattice + ConstantRange proofs; effects; memory SSA; guards + discharge.
- x86-64 backend: linear-scan + XMM pool, compare→branch fusion, GVN/redundancy elimination, trap stubs, stack maps. **Meets gcc axis on mandelbrot.**
- Three tiers: **T1** (Chaitin-Briggs, guards, trap tables, OSR, inlining), **T2** (PIC-generic, 16-entry PICs, OSR counters), **T3** (bytecode interpreter).
- **Tier dispatch + demotion latch** wired into the driver (`tiers/dispatch.rs`).
- **T0 runtime codegen** (real `AstLowerer`→`X86Codegen` pipeline).
- **PGO consultation** (`--profile` drives pinned-set weighting + tier selection).
- Passes: **10 BCE** (`opt/bce.rs`), **14 LICM** (`opt/licm.rs`), **18.5 derived-pointer verifier** (`verify.rs`, wired into `compile_with_tiers`).
- **16 perf-map** (`backend/perfmap.rs`, `JX_PERF_MAP=1` → `/tmp/perf-<pid>.map`).
- ELF emission (`backend/elf.rs`).

### Left (in priority order)
1. **Array-element codegen quality** — spilling, length caching, BCE wiring (§1). *The main thing.*
2. **LSR / loop strength reduction** (Readme 6.2, pass 10) — not done.
3. **Escape analysis + scalar replacement** (Readme pass 12) — not done.
4. **String operations** — concatenation, Rope (Readme Part 9) — currently clean rejections.
5. **Collections** — Map/Set/WeakMap (Readme Part 8, pass 07) — currently clean rejections.
6. **DWARF `.debug_line`** (Readme Part 16) — not done (perf-map is done).
7. **GC integration** — collector is complete+tested but not wired (needs backend allocation rewrite + safepoints + write barriers + the derived-pointer discipline; deferred as high-risk).
8. **V8 axis** — 2–5x faster than V8 on typed code; currently ~parity. Blocked on §1.

---

## 3. Environment note
- **No runnable V8 `d8`/`c8` shell exists** on this box — only the V8 *source* tree (`/home/azureuser/dataset/v8`, must not be built) and **node v22.23.3, which embeds the same V8 12.4 engine**. node is therefore the V8 reference for all measurements above (the benchmark harness already treats it as such).
