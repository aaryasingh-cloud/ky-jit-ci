# JX-IR — Agent Instructions (Controlled by BASELINE.md)

> **⚠️ CONTROLLING DOCUMENT: `/home/kumarr/extraction/dataset/BASELINE.md`** (= `/home/azureuser/dataset/BASELINE.md`)
>
> This AGENTS.md is the implementation roadmap for `/home/kumarr/extraction/dataset/data/ky-jit/ir/` derived from BASELINE.md. BASELINE.md contains the freeze order: 7 findings, 5 contracts, milestone order (M1–M5), performance admission gates, and freeze rule. This document maps those to concrete phases, file ownership, and agent coordination for this crate.

**Project**: JX-IR Metal — Dual-path JavaScript engine (JX-VM bytecode + JX-Metal native via LLVM) with PC-SSA proof-carrying IR, independent verifier, SPP/UDDP adapter.

**Repository**: `/home/azureuser/dataset/data/ky-jit/ir/` (= `/home/kumarr/extraction/dataset/data/ky-jit/ir/`)  
**Date**: 2026-11-16  
**Status**: Refreshed 2026-11-16 — the legacy native path (tier dispatch, T2/T0 codegen, ELF, PGO, deopt resumer, PEO, escape+SROA, strings, Map/Set/WeakMap, real-guard-word ICs, eval/Function/with/Proxy/Reflect, GC internals, dynamic invalidation/recompile) **landed and is verified in `src/`** (see §1). JX-VM bytecode + PC-SSA Phase A are complete; JX-MSSA D1–D5 landed. Remaining work is listed honestly in §1.1 and ordered in §3. Still aligned with BASELINE.md freeze order — **no architectural redesign; execute the plan**

---

## 1. Current Implementation Status (Round 14 + 2026-11-16 refresh)

| Area | File(s) | Tests | Status |
|------|---------|-------|--------|
| PC-SSA Foundation (Phase A) | `src/ir/pcssa/` | 134 (was 112 at Round 14) | **Complete** — IDs, edges, values, blocks, CFG, builder, φ, TDZ, structural/dominance/effects verification, transform, runtime, SPP adapter, gate, **real `PcOp` op enum in `pcssa/ops.rs`** |
| GC Hardening (Phase B) | `src/gc/` | 95 (was 74) | **Complete** — Roots, safepoints, barriers, compaction, weak, incremental, gate |
| VM Bytecode Execution (Phase C) | `src/vm/`, `src/lower/` | 107 + 111 (+ conformance) | **Complete** — Bytecode format, structural verifier, interpreter, TDZ (CheckTDZ), exceptions (try/catch/finally/throw), frames, modules, eval, finally-on-return via plan_unwind |
| IC/Feedback | `src/ic/vm_ic.rs`, `src/ic/feedback.rs`, `src/ic/full_ic.rs` | 190 (was 22+14) | **Complete** — Bounded site table, feedback vectors; **real-shape ICs keyed on the real object-header guard word** (see 2026-11-16 rows below) |
| Parser Parity | `src/frontend/parser.rs`, `oxc_adapter.rs` | 185 | **Complete** — Custom parser accepts try/catch/finally/throw; Oxc adapter differential tests pass |
| JX-MSSA (D1–D5) | `src/backend/mssa.rs`, `src/backend/mssa/{frame,continuation,reloc}.rs` | 21 | **Complete (D1–D5 landed 2026-11-16)** — MType, RegClass, MOp (incl. ICmp/FCmp/Const/Convert/shifts/Trap/Deopt/Guard/AddrOf), MssaBuilder, PcssaFunctionView, stack frame/spill/safepoints (D3), continuation links + callback-return state maps (D4), relocations (D5). Was "D1/D2 in progress, tests queued" at Round 14 — superseded 2026-11-16 |
| T1 Numeric (E1) | `src/opt/t1_numeric.rs` | 24 (was 8) | **Complete** — T1Fact model, 4 transforms, witness checking, IndependentVerifier validation |
| Fact Producers | `src/opt/fact_producers.rs` | 15 | **Complete (landed 2026-11-16)** — port of `bce.rs` (`array_const_len`, `length_lower_bound`, `loop_iv_range`, `traces_to`) → T1Fact producers over the **real `PcOp` from `pcssa/ops.rs`** (the former "local PcOp mirror" gap is closed). Was "**STUB**, 0 tests" at Round 14 — superseded 2026-11-16 |
| Kernel Checksums | `tests/final_net.rs` + `jx bench/jx/<k>.js` | 5 + 27 | **Verified unchanged 2026-11-16** by running the binary — fib=832040, mandelbrot=97350000, spectral=0, fannkuch=-29539, nbody=-5902 |

### 2026-11-16 refresh — legacy native path: landed and verified in `src/`

These were listed as stubs/gaps in earlier revisions; all are now real and tested (verified 2026-11-16 by reading `src/` and running the per-module tests / integration suites quoted):

| Area | File(s) | Evidence |
|------|---------|----------|
| Tier dispatch | `src/tiers/dispatch.rs`, called by driver | `compile_with_tiers` is called by `src/bin/jx.rs:567` (and `src/ffi.rs:293`); demotion latch + resume table; `tiers::` lib tests 111 green |
| T2 codegen | `src/tiers/t2_pic.rs` | Real `emit_code` at :1656; one **OSR counter per loop header** (`func.osr_counters`, :370–374); PIC tables + megamorphic hub |
| T0 codegen | `src/dynamic/t0_runtime.rs` | `T0Compiler::compile_eval`/`compile_callable` route parse → real `AstLowerer` → **real `X86Codegen` (x86-64 backend)**; reachable via eval/`Function` through the `FID_EVAL_COMPILE` host helper + `EVAL_COMPILER` global installed by the driver; `dynamic::` 36 green, `tests/dynamic.rs` 19 green, `tests/evalruntime.rs` 4 green |
| ELF emission | `src/backend/elf.rs` | Hand-written ELF header/phdrs/shdrs + mini-linker over the checked-in `runtime.c` object (no external linker); `-o` path in `src/bin/jx.rs:88`; `tests/elf.rs` 7 green |
| PGO | `src/pgo/drift.rs`, `src/bin/jx.rs` | Profile collection + serialization (`pgo::drift::persistence::save/load_profile`) + drift detection; `--profile <p>` loads a profile and drives the **pinned-set weighting in PROFILE mode** (`src/bin/jx.rs:143–174`); `--pins` reports the metric; `tests/profile_cli.rs` green |
| Deopt / resume | `src/tiers/dispatch.rs`, `src/ssa/braun.rs`, `src/backend/x86_64.rs` | Resume data structures (`ResumeTable`/`ResumeEntry`/`ResumeStep`/`CanonicalHome`) + `emit_resumer` (`dispatch.rs:860`); **trap stubs wired to the resumer** via `X86Codegen.resumer: Option<usize>` (`x86_64.rs:4246` — `Some(addr)` makes every stub jump to the resumer) plus the per-trap `resume_addr` table (`braun.rs:500–540`, `set_resume_addr`/`resume_addr_of`) |
| PEO register allocation | `src/ssa/braun.rs`, `src/backend/x86_64.rs` | **Replaced linear-scan-only**: PEO (`perfect_elimination_ordering`, `color_reverse_peo`, `chromatic_number`) + hybrid `color_pool` — PEO colouring when the graph is chordal and pool ≥ χ, linear-scan fallback with `peo_fallback` flag (`x86_64.rs:5568–5662`); optimality pinned by tests (`peo_colouring_is_optimal_when_the_pool_is_big_enough`) |
| Escape analysis + alloca + SROA | `src/opt/escape.rs`, `src/backend/x86_64.rs` | `opt::escape` 32 green; `NoEscape` licenses a stack **alloca**, SROA breaks small objects into registers (`SROA_MAX_FIELDS=4`, `SROA_MAX_ELEMS=8`); backend consumes the published table via `set_escape_table` / `X86Codegen.escape` (`x86_64.rs:1519–1537, 4250`) |
| Strings | `src/backend/runtime.c`, `src/lower/ast_to_ssa.rs`, `src/vm/ops_strings.rs` | Concat (`jx_str_concat`), indexing/length (`jx_str_charat`, `jx_str_length`), **runtime compare** (`jx_str_eq`/`jx_str_cmp`); **Latin1/UTF16** representation (`Type::Latin1String`/`UTF16String`; UTF16 concat is a clean rejection). `tests/strconcat.rs` 10, `tests/strindex.rs` 11, `tests/strings.rs` 6 — all green |
| Map/Set/WeakMap | `src/backend/runtime.c`, `src/lower/ast_to_ssa.rs`, `src/gc/weak.rs` | Map/Set hash tables in runtime.c + lowering (`Type::MapObject`/`SetObject`); **WeakMap** via ephemeron tracking in the GC (`generational.rs:2447`, `gc/weak.rs`). `tests/collections.rs` 8 green |
| ICs on real guard words | `src/ic/full_ic.rs` | Entries keyed on the **real object-header guard word** `[u16 shape_id | u16 flags]` read by `backend::x86_64::object_guard_word` off live heap objects; mono/poly/megamorphic lookup by guard word (`lookup_guard_word`); `ic::` 190 green |
| eval / Function / with / Proxy / Reflect | `src/dynamic/{t0_runtime,with_scope,proxy_ops,code_cache}.rs`, `tests/dynamic.rs` | **Working**: direct + indirect eval, `Function` constructor (code cache), `with` scope chain, Proxy/Reflect lower to working typed `ProxyObject` code (`proxy_and_reflect_lower_to_working_code`). `tests/dynamic.rs` 19 green |
| GC internals | `src/gc/generational.rs` + `gc/{barriers,compaction,concurrent,incremental,weak,roots,safepoints,gate}.rs` | **Shape-driven `object_size`** (:1267), segregated old-gen **free list** (:787), **compaction** (`compaction.rs`), copying nursery — minor collection in **microseconds (~4µs class)**, **write barriers** (slot old→young + SATB), **incremental marking <1ms**, **ONE background concurrent marker thread** (`concurrent.rs`, `test_concurrent_pause_under_1ms`), **cycle-no-leak proven** (`weak.rs::ephemeron_cycle_no_leak`, `gate.rs:501`). `gc::` 95 green |
| Dynamic infra | `src/dynamic/proto_invalid.rs`, `src/dynamic/recompile.rs` | **Proto-mutation invalidation**: epoch bump on the real prototype guard word invalidates dependent IC entries; **T0→T1 recompile** past a hot threshold with demotion latch (bounded, sound). `dynamic::` 36 green |

**Total lib tests**: 1533 listed. The Round-14 line "1031 passed / 8 failed (all 8 = pre-existing `backend::x86_64::simd::*`)" is **superseded 2026-11-16**: per-module runs are all green, including `backend::x86_64::simd` 28/28 (the SPP agent's old failures are fixed). The full single-process `cargo test --lib` run **OOMs in this container (environmental)** — run per-module (see §8).

### 1.1 What is NOT built (verified 2026-11-16)

Honest remaining list — each item checked against `src/` on 2026-11-16:

1. **GC backend safepoint wiring** — the four poll sites (allocation slow path, loop back edge, function entry, stack-map handshake) are **documented** in `src/gc/generational.rs` ("Safepoints, and where the backend would emit the poll", ~:80–110) and `src/gc/safepoints.rs:130–156`, but `src/backend/x86_64.rs` still emits none (`safepoints: Vec::new()`). The background marker is therefore not yet sound to enable.
2. **Tiers calling `set_resume_addr`** — the per-trap `resume_addr` table exists (`ssa/braun.rs:521`) but only tests populate it; `src/tiers/` never calls it, so the resumer is fully wired only where `X86Codegen.resumer` is set. Complete the wiring.
3. **SROA tuning knobs** — `SROA_MAX_FIELDS`/`SROA_MAX_ELEMS` are fixed constants (`opt/escape.rs:99–102`); no adaptive tuning.
4. **String Ropes** — `Type::RopeString(_)` exists in the type lattice but there is no rope implementation (concat always copies).
5. **Transcendentals** — no libm/foreign-call path (`ast_to_ssa.rs:10358–10360, 10809`); `exp`/`log`/trig beyond `sqrt` clean-reject.
6. **Mach-O / DWARF on the custom backend** — `backend/elf.rs` is ELF-only (`.eh_frame` not emitted); DWARF exists only on the JX-Metal LLVM path (`backend/llvm/debug.rs`). Perf-map is done (`backend/perfmap.rs`).
7. **V8 perf axis** — the `remaining.md` §1 table predates the SPP-bridge fix (§0) and the nbody cell is invalid (int `/` truncation); re-measure the 4 stale kernel cells against node v22.23.3.
8. **Full-suite single-process OOM** — environmental in this container; run `cargo test --lib` per-module.
9. **fannkuch BCE discharge** — still blocked on soundness (nested grow-path loops break `traces_to`; needs SCC/fixpoint loop-invariance). Deferred (reports.md §8).
10. **SPP/UDDP internals** — another agent's domain; `src/spp_bridge.rs` frozen (see §5 rule 5).

---

## 2. Review Freeze Order (From BASELINE.md — Immutable)

### Seven Findings (Mandatory Corrections)
| # | Finding | Correction in BASELINE |
|---|---------|------------------------|
| **F1** | Callback return can consume stale assumption | **C1 Callback-Return Protocol**: exact invalidation triggers, recheck points, failure exits, resume phases |
| **F2** | Stack maps needed before backend knows final registers | **C4 State Reconciliation**: Logical state (PC-SSA) → backend emits machine locations → packager reconciles |
| **F3** | Valid fact ≠ valid rewrite (e.g., deleting observable getter) | **Optimization Verification**: Verify semantic/effect preservation, not just proof facts. Checker replays approved rules. |
| **F4** | Packaging/bytecode fallback deferred to P9 | **M1 Packaged Bytecode Path**: Bytecode builder, verifier, loader, host API, object/string/call runtime, initial precise GC — FIRST executable milestone |
| **F5** | No single executable definition of fast property rules | **C2 Guard Recipes**: One vocabulary of guards + terminal actions. VM and PC-SSA share same recipes. |
| **F6** | Transitive world match discards unrelated functions / encodes process-local identities | **C3 Package Format**: Separate package compatibility, per-variant build deps, live realm bindings. Serialize symbols/assumptions. |
| **F7** | Arbitrary block entry, inlining, partial escape multiply state-map obligations | **OSR Admission**: Start with function entry + few explicit exits. Admit loop entry + adaptive compilation using whole-pipeline cost. |

### Five Contracts (Specification Tasks — Complete Before Dependent Features)
| Contract | Required Result | Dependent Work |
|----------|----------------|----------------|
| **C1: Callback-Return Protocol** | Exact invalidation triggers, recheck points, failure exits, resume phases | Native execution, deopt, OSR |
| **C2: Guard Recipes** | Enumerated guards, terminal actions, retry rules, generic fallback | VM ICs, PC-SSA property ops, native property fast paths |
| **C3: Package Format** | Versioning, hashes, signatures, manifest, compatibility rules | Loader, artifact cache, native variant selection |
| **C4: State Reconciliation** | Logical-to-machine value mapping, missing-location handling, coverage verification | Backend lowering, packager, deopt continuation |
| **C5: Numeric Kernel** | Exact semantic acceptance tests for signed zero, NaN, overlap, exceptions | T1 numeric transforms, SPP vectorization, LLVM backend |

### Milestone Order (Strict — Do Not Deviate)
| Milestone | Deliverable | Evidence to Unlock Next |
|-----------|-------------|------------------------|
| **M1** | **Packaged Bytecode Path** — Bytecode builder, verifier, loader, small host API, object/string/call runtime, initial precise GC. Fresh process loads packaged program → checked output. | Startup phases + populated memory measured. Comparator baselines established. |
| **M2** | **Fast Ordinary JS** — Shared guard recipes, bounded ICs, core built-ins, both real applications running in bytecode. Freeze first internal ABI after allocation/layout measurements. | Independent semantic tests pass. Profiles show dominant operations on held-out inputs. |
| **M3** | **Native Round Trip** — LLVM, one own-data read across callback, checked direct call, scalar Float64Array kernel, logical + final machine maps. Load package on both CPUs. | Forced exits, callback mutation, exception propagation, moved roots, missing native variants → all correct. Complete-program native on/off deltas reported. |
| **M4** | **First Release Candidate** — Per-unit artifact reuse, offline profile-guided selection, startup layout, only native variants justified by corpus. | Competitive gates applied. Miss on object/string → work directed to measured bottleneck. |
| **M5** | **Conditional Expansion** — Trial SPP vs LLVM vectorization. Trial adaptive compilation. Add partial escape, second backend, or task scheduling only against named limiting workload. | Each feature improves preregistered end-to-end metric within code-size, metadata, latency limits. Failed trial leaves release path usable. |

### Performance Admission Gates (Every Optimization Must Pass)
| Metric | Why It Matters |
|--------|----------------|
| Instructions per operation | Generated-code efficiency |
| Cycles per operation | Actual execution cost |
| Branch mispredictions | Poor control-flow decisions |
| Cache misses | Memory-access inefficiency |
| Allocations per operation | Runtime + GC overhead |
| Native code size | Prevents excessive specialization |
| Compilation time | AOT build cost |
| Peak + steady-state RAM | Low-memory objective |
| Exit + guard frequency | Expensive fallback behavior |

**Benchmark against**: Fully warmed-up V8 (throughput reference), Hermes bytecode (primary AOT peer), Hermes native AOT (shermes), QuickJS (small embeddings), V8 JITless (runtime-code-gen-restricted), SpiderMonkey/JSC (broader throughput).

### Freeze Rule (Controlling Principle)
> **No architectural feature is accepted merely because it is theoretically powerful. It must have:**
> 1. A precise semantic contract
> 2. An implementation owner
> 3. An independent correctness check
> 4. A measurable benefit
> 5. A defined fallback

**Applies equally to**: LLVM, SPP/UDDP, DORADD, SIMD, OSR, future backends, any new IR tier, any new optimization pass.

---

## 3. Where to Start — remaining-work order (2026-11-16)

The Round-15 actions (Fact Producers; MSSA D3–D5) are **done** — superseded 2026-11-16 (15 and 21 tests green respectively). The current remaining-work order, per §1.1:

1. **GC backend safepoint wiring** — emit the four documented poll sites in `src/backend/x86_64.rs` (`gc/generational.rs` ~:80–110, `gc/safepoints.rs:130–156`); makes the background concurrent marker sound to enable. **Owns**: `src/backend/x86_64.rs` poll emission + `src/gc/safepoints.rs`.
2. **Fully wire the resumer** — have `src/tiers/` call `ssa::braun::set_resume_addr` per trap so the per-trap `resume_addr` table is populated outside tests. **Owns**: `src/tiers/dispatch.rs` ONLY.
3. **JX-MSSA → LLVM vertical slice (M3)** — D1–D5 are in; next is `src/backend/llvm/builder.rs` lowering MSSA → LLVM IR for one scalar Float64Array kernel, with differential harness vs the generic path. **Owns**: `src/backend/llvm/`.
4. **SROA tuning knobs** (`opt/escape.rs` constants → measured policy), **string Ropes**, **transcendental/libm path** (`ast_to_ssa.rs` foreign-call), **Mach-O/DWARF** on the custom backend.
5. **Re-measure the V8-axis kernel cells** (`remaining.md` §1; node v22.23.3 oracle) — 4 stale cells; keep the 5 checksums invariant.
6. **Tests**: run `cargo test --lib` **per-module** (full single-process run OOMs in this container — environmental, §8).
7. **Do NOT touch** `src/spp_bridge.rs` / SPP-UDDP internals — another agent's domain.

---

## 4. Agent Coordination Protocol

| Round | Agents | Ownership |
|-------|--------|-----------|
| 15 | 2 | Fact Producers + MSSA D3–D5 — **both landed 2026-11-16** (superseded) |
| 16+ | 4 | Remaining work per §3: GC safepoints, resumer wiring, M3 LLVM slice, plus VM hot-paths (async, arrays, strings, collections, builtins) and Metal correctness (call-order, closures crash). Disjoint file ownership still enforced. |
| 17+ | **always 4** | **Continuous bottleneck-improvement loop** (see §4a): keep all 4 slots filled at all times with bottleneck-fix workers; when a slot frees, immediately launch the next-ranked fix from the worktrack queue. |

### 4a. Continuous bottleneck-improvement loop (standing directive)

**Never leave a slot idle.** The moment a subagent finishes, launch the next-ranked improvement from the worktrack queue. The loop is:

1. **Measure** — an analysis agent profiles the current binary (speed: per-op instructions/cycles + hotspot functions; memory: allocs/op + GC + RSS; overhead: dispatch/IC/call/property; competitive: jx vs node/V8/QuickJS/Hermes) and reports a ranked bottleneck list with data + owning files.
2. **Queue** — append the ranked bottlenecks to the worktrack queue with: source, measured impact (%, ns/op, allocs/op), owning file(s), proposed fix, risk.
3. **Fix** — launch a worker per bottleneck (disjoint file ownership), with a hard soundness contract (kernels exact, no SIGSEGV, never a wrong answer, gate 0 attributable, byte-identical where applicable) and an A/B (frozen pair, min-of-N) proving the measured win.
4. **Record** — every landed fix appends one line to the metrics log (`/tmp/opencode/t262_metrics.md`): session, change, A/B numbers, gates, checksums.
5. **Repeat** — re-measure after each wave; the ranking updates as bottlenecks move.

**Worktrack files (VPS: `/mnt/sharedata/worktrack/`):**
- **`KYJIT-BOTTLENECK-QUEUE-20261222.md`** — **the KY-JIT (engine) queue/tracker** (this project; wave-based, `[DONE Wxx]` + metrics + Rule).
- `/tmp/opencode/t262_metrics.md` — the per-fix metrics log (this environment).
- `w425a-bottlenecks.md` + `BOTTLENECK-QUEUE-20261219.md` — the **sibling KYVELIX browser** trackers (scraping/rendering stack). Same format/rule; read them for the worktrack convention, but do not confuse their W-waves with ky-jit work.

**Current ranked queue (from the 2026-12-22 wave — see the metrics log for full data):**
| # | Bottleneck | Impact | Owning file | Status |
|---|-----------|--------|-------------|--------|
| 1 | Metal admission probe interval solver | 99.6% fannkuch, 99.1% nbody, 73% mandelbrot; codegen already ≥ V8 without it | `src/bin/jx/llvm_entry.rs` | **fix in flight** |
| 2 | Property-access hit path (5 guard layers, TLS RefCell, hashbrown probe) | 21.3% VM self-time, 99.9987% hits | `ops_objects.rs`, `ops_classes.rs`, `vm_ic.rs` | **fix in flight** |
| 3 | Allocator traffic (`add()` 3 allocs; `prop_key_name` String per array elem) | 16.3% VM self-time | `helpers.rs`, `interpreter.rs` | **fix in flight** |
| 4 | Four-level re-dispatch (`decoded_epoch`→`step_instr_cached`→`exec_rest`→`exec_phase2`) | 17% VM self-time; array-read loop 64.6% dispatch | `interpreter.rs` | queued |
| 5 | Call machinery (712-byte `Frame`, `handlers.clone()`/call, ~3.7 µs/call) | 14.5% VM self-time | `ops_calls.rs`, `interpreter.rs` | queued |
| 6 | `Value` is 32 B (box `BuiltinMethod` payload → 16 B) | 10.1% clone/drop | `src/runtime/value.rs` | queued (high risk) |
| 7 | GC full mark+compact every ~4000 allocs; 356 B/live 3-field object | 66% of alloc-heavy runs; 6–8× V8 | `runtime/value.rs`, `vm/helpers.rs` | queued |
| 8 | `Heap::object_at` (6 dependent loads + 3 bounds + 2 tags/field) | 5.4% VM self-time | `runtime/value.rs`, `gc/generational.rs` | queued |
| 9 | Bytecode bloat (`Lt`+`Not`+`Jcc`, redundant `ToNumeric`, `Str` per global write) | ~30% of dispatched opcodes for scalar loops | `semantic_to_bytecode.rs` | queued |

**Benchmark reference:** node/V8 is the primary oracle. Richards-50k VM-only is the headline VM workload (~150 ns/opcode, 170× node). The 5 kernels are the native-workload headline (jx already beats node once the Metal probe is fixed).

**Concurrency Rules**:
1. **Max 4 agents parallel** (enforced)
2. **Disjoint file ownership** — no two agents edit same file
3. **Shared target dir** `/mnt/temp/cargo-target` (NOT /tmp; the old `/mnt/sharedata/tmp/opencode/target-*` dirs are superseded 2026-11-16) — use separate dirs (`/mnt/temp/cargo-target-<phase>`) only when a build breaks
4. **Build break protocol**: If build fails on file you don't own → wait 60s, retry (max 8×)
5. **Checkpoint backups** before each round: `/tmp/opencode/backup-round-<N>/`
6. **No deletions without Migration Matrix approval** — every deletion requires gate pass
7. **Tests per-module**: `cargo test --lib --target-dir /mnt/temp/cargo-target <module>` — the full single-process run OOMs in this container (environmental, 2026-11-16)

---

## 5. Hard Constraints (All Phases)

1. **5 kernel checksums MUST NOT CHANGE**: fib=832040, mandelbrot=97350000, spectral=0, fannkuch=-29539, nbody=-5902 (re-verified 2026-11-16 via `/mnt/temp/cargo-target/debug/jx bench/jx/<k>.js`)
2. **No SIGSEGV/SIGABRT**; deterministic; no compiler panics outside `#[cfg(test)]`; no stray `eprintln`/`println` in `src/`
3. **Soundness first**: Wrong optimization = crash. Fall back to generic path.
4. **Behavioral coverage preserved** — not test count
5. **SPP/UDDP internals**: Never redesign — only adapter contract (`src/spp_bridge.rs` frozen, separate agent's domain)
6. **Existing working components functional** until replacement proven (Migration Matrix in BASELINE §7)
7. **Max 4 agents parallel**; disjoint file ownership; backup before each round
8. **Build target dir**: `/mnt/temp/cargo-target` (superseded 2026-11-16: the old `/mnt/sharedata/tmp/opencode/target-*` paths); binary at `/mnt/temp/cargo-target/debug/jx`

---

## 6. Component Classification (Per BASELINE §7)

| Component | Classification | Deletion Criteria |
|-----------|----------------|-------------------|
| Custom Parser (`parser.rs`) | **Replace** (after parity) | Oxc adapter passes differential tests on declared subset |
| Custom AST (`ast.rs`) | **Reuse as JX Semantic Model** | **Never** — evolves into JX semantic frontend |
| Braun SSA (`braun.rs`) | **Reuse/Evolve → PC-SSA Builder** | **Never** — becomes PC-SSA builder |
| PEO Regalloc | **Landed 2026-11-16; Keep/Benchmark** | LLVM/Cranelift RA ≥ PEO on JX workloads (M3 gate) |
| x86-64 Backend (`x86_64.rs`) | **Keep Temporarily** | LLVM vertical slice passes differential tests (M3 gate) |
| BCE Pass (`bce.rs`) | **Ported 2026-11-16 → T1 Fact Producers** (`opt/fact_producers.rs`, 15 tests) | T1 numeric transforms verified |
| LICM Pass (`licm.rs`) | **Port/Evolve → T1/T5** | T1/T5 transforms verified |
| Escape Analysis (`escape.rs`) | **Landed 2026-11-16** — analysis + alloca + SROA wired into `x86_64.rs` (32 tests); knobs remain (§1.1 #3) | T4 escape analysis verified |
| Real-Shape ICs (`full_ic.rs`) | **Landed 2026-11-16** — keyed on real object-header guard words; VM ICs + feedback verified | VM ICs with feedback verified |
| T0 Runtime (`t0_runtime.rs`) | **Landed 2026-11-16** — real x86-64 codegen; eval/Function working (`tests/dynamic.rs` 19 green) | VM eval working |
| Tier Dispatcher (`tiers/`) | **Landed 2026-11-16** — `compile_with_tiers` called by driver (`bin/jx.rs:567`); resumer wiring via `set_resume_addr` remains (§1.1 #2) | Dispatches to JX-VM + JX-Metal |
| SPP Bridge (`spp_bridge.rs`) | **Keep Until Adapter Works** | SPP adapter verified + JX verifier passes |
| Generational GC (`generational.rs`) | **Landed 2026-11-16** — internals complete + tested (95 tests); backend safepoint wiring remains (§1.1 #1) | M1 gate passes |
| Deopt Resumer (`dispatch.rs`) | **Landed 2026-11-16** — ResumeTable + trap-stub→resumer wired; `set_resume_addr` call from tiers remains | Full continuation model working |
| Runtime Helpers (`runtime.c`) | **Keep/Refactor → `src/runtime/`** | Moved, used by VM + native |

---

## 7. Mapping: Review Findings → PC-SSA Docs → Implementation

| Finding | PC-SSA Doc | Implementation Location |
|---------|------------|------------------------|
| F1 Callback | `pc_ssa.md` §4.3, §9 | `src/vm/continuation.rs`, `src/backend/mssa/continuation.rs` |
| F2 Stack Maps | `pc_ssa.md` §10, `FINAL.md` §5.1 | `src/backend/mssa/frame.rs`, `src/artifact/validate.rs` |
| F3 Effect Preservation | `pc_ssa.md` §6, §7 | `src/verify/`, `src/opt/` |
| F4 Early Packaging | `FINAL.md` §9, review Milestone 1 | `src/artifact/`, `src/vm/loader.rs` |
| F5 Guard Recipes | `pc_ssa.md` §5, `FINAL.md` §3.3 | `src/ic/vm_ic.rs`, `src/ir/pcssa/ops.rs` |
| F6 Package Format | `FINAL.md` §9, review §3 | `src/artifact/format.rs`, `src/vm/modules.rs` |
| F7 OSR Admission | `FINAL.md` §5.5, review §3 | `src/vm/osr.rs` (future), `src/backend/mssa/continuation.rs` |

---

## 8. Commands

```bash
# Build the driver binary (verified 2026-11-16: clean, binary at debug/jx)
cd /home/azureuser/dataset/data/ky-jit/ir
cargo build --bin jx --target-dir /mnt/temp/cargo-target

# Verify kernel checksums with the binary (verified 2026-11-16)
for k in fib mandelbrot spectral fannkuch nbody; do
  printf "%s=" "$k"
  /mnt/temp/cargo-target/debug/jx bench/jx/$k.js 2>/dev/null
done
# fib=832040 mandelbrot=97350000 spectral=0 fannkuch=-29539 nbody=-5902

# Run lib tests PER-MODULE (full single-process `cargo test --lib` OOMs in this
# container — environmental, 2026-11-16)
cargo test --lib --target-dir /mnt/temp/cargo-target gc::
cargo test --lib --target-dir /mnt/temp/cargo-target tiers::
cargo test --lib --target-dir /mnt/temp/cargo-target ic::
cargo test --lib --target-dir /mnt/temp/cargo-target opt::fact_producers
cargo test --lib --target-dir /mnt/temp/cargo-target opt::escape
cargo test --lib --target-dir /mnt/temp/cargo-target backend::mssa
cargo test --lib --target-dir /mnt/temp/cargo-target backend::x86_64::simd   # 28/28 green 2026-11-16
cargo test --lib --target-dir /mnt/temp/cargo-target vm::
cargo test --lib --target-dir /mnt/temp/cargo-target lower::
cargo test --lib --target-dir /mnt/temp/cargo-target frontend::
cargo test --lib --target-dir /mnt/temp/cargo-target ir::pcssa
cargo test --lib --target-dir /mnt/temp/cargo-target dynamic::

# Integration suites (drive the real binary; locate it via CARGO_TARGET_DIR)
cargo test --test final_net --test elf --test dynamic --test strings --test collections \
  --test strconcat --test strindex --test vm_ic --test evalruntime --test profile_cli \
  --target-dir /mnt/temp/cargo-target
```

---

## 9. Reminders for Agents

- **Read BASELINE.md first** — it is the controlling document
- **This file** maps BASELINE to concrete file ownership and coordination for this crate; refreshed 2026-11-16 — superseded claims are marked with the date, not deleted
- **JX-VM (bytecode) is complete; the legacy native path (tiers/T0/T2/ELF/PGO/PEO/escape/GC/strings/collections/dynamic) is landed and verified** — JX-Metal (PC-SSA → MSSA → LLVM) is the active work
- **Pinned-set metric is the only performance number that matters** (BASELINE §5)
- **Correctness never depends on speculation** — generic path is the correctness floor
- **No φ-nodes in PC-SSA** — EdgeId-keyed φ-nodes only
- **Region allocation only** — no per-node malloc
- **Guards are first-class IR** — not backend magic
- **Never return a pointer to a dropped buffer** — own your machine code
- **Finish what you start** — a half-built feature is worse than none
- **Rebuild immediately before trusting any result** — record the md5 next to every number
- **Never write a number you did not measure, and never delete history**
- **Run tests per-module** — the full single-process lib run OOMs in this container (environmental)
- **SPP/UDDP internals are another agent's domain** — do not touch `src/spp_bridge.rs` or `src/backend/x86_64.rs` simd code
- **Own your files** — disjoint ownership enforced

---

*End of AGENTS.md — BASELINE.md remains the authoritative controlling document*

### Canonical Test262 release gate (2026-11-25)
Use the frozen strict completion-witness assessor and scenario ledger in
`reports/t262_verify/STRICT_BASELINE.md` for all release compatibility claims.
The old eshost harness is diagnostic only. Never count unverified scenarios,
never weaken assertions or verifier checks, and do not sum results across binaries.
