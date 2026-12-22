# Existing Component Migration Matrix

- **Status**: Phase 0 deliverable (AGENTS.md §0.1/§0.2). **Required before any deletion.**
- **Rule**: no component is deleted without an approved replacement acceptance criterion and
  a passed gate (AGENTS.md §4.2 rule 6, §4.3). Decisions: Reuse / Refactor / Replace /
  Retire / Keep-temporarily.
- **Sources**: `reports.md` (2026-11-06), `remaining.md`, source tree survey 2026-11-07.

| # | Subsystem | Current implementation | Dependencies | Tests & measured results | Target responsibility | Decision | Replacement acceptance criteria | Deletion permitted after |
|---|-----------|------------------------|--------------|--------------------------|-----------------------|----------|--------------------------------|------------------------|
| 1 | Lexer | `src/frontend/lexer.rs` (1463 ln) | parser.rs | 734 lib tests | Oxc adapter input path | **Replace** (with Oxc) | Oxc adapter parity + differential tests on declared subset | Phase 1 gate |
| 2 | Parser | `src/frontend/parser.rs` (2914 ln) | lexer.rs, ast.rs | 734 lib + syntax tests; `CLOSED_WORLD_FORBIDDEN` gate | JX semantic frontend | **Refactor** (keep JX model) | Oxc adapter parity + differential tests | Phase 1 gate |
| 3 | AST | `src/frontend/ast.rs` (875 ln) | parser.rs | syntax/dynamic tests | JX semantic model (`semantic.rs`) | **Reuse** (as JX model) | Not coupled to Oxc AST | Never (evolves) |
| 4 | AST→SSA lowering | `src/lower/ast_to_ssa.rs` (18174 ln) | ast.rs, ssa/braun.rs | 734 lib, 1200+ integration, eval/Proxy rejects | `lower/semantic_to_bytecode.rs` + PC-SSA builder | **Replace** | Bytecode VM passes conformance + differential on declared subset | Phase 2 gate |
| 5 | Braun SSA | `src/ssa/braun.rs` (2021 ln) | ir/types.rs | 734 lib; PEO regalloc on top | PC-SSA builder (`ir/pcssa/builder.rs`) | **Reuse/Evolve** | Sealed-block construction works for PC-SSA | Never (evolves) |
| 6 | IR types | `src/ir/types.rs` (939 ln) | braun.rs | type lattice tests | `ir/pcssa/types.rs` | **Evolve** | Semantic types separate from machine repr (FINAL.md §5.2) | Never (evolves) |
| 7 | Shapes | `src/ir/shapes.rs` (346 ln) | braun.rs (Shape/ShapeId) | objshape/shapemerge tests | runtime/objects.rs + pcssa/facts | **Integrate** | Shape = layout only; separate facts for nullness/descriptor/proto | Never (evolves) |
| 8 | Guards/trap table | `src/ir/guards.rs` (1110 ln) | tiers/t1_speculative.rs | deopt tests | pcssa/facts + continuation | **Evolve** | Guard declares fail point + effect phase (FINAL.md §13) | Phase 4 gate |
| 9 | Effects | `src/ir/effects.rs` (444 ln) | ir/ | effect tests | pcssa effect model | **Evolve** | Matches FINAL.md §6.5 Effects struct | Phase 4 gate |
| 10 | MemorySSA | `src/ir/memory_ssa.rs` (226 ln) | effects.rs | — | pcssa/memory.rs overlay | **Evolve** | Virtual memory-dependence + alias queries | Phase 4 gate |
| 11 | BCE pass | `src/opt/bce.rs` (897 ln) | braun.rs | BCE debug `JX_BCE=1`; fannkuch blocked (soundness) | `opt/t1_numeric.rs` | **Port/Evolve** | T1 numeric transforms verified; fannkuch needs SCC/fixpoint loop-invariance | Phase 7 (T1) gate |
| 12 | LICM pass | `src/opt/licm.rs` (931 ln) | braun.rs | multi-block soundness tests | t1_numeric.rs, t5_loop.rs | **Port/Evolve** | T1/T5 transforms verified | Phase 7 gate |
| 13 | Escape analysis | `src/opt/escape.rs` (2082 ln) | ir/ | 23 unit tests | `opt/t4_escape.rs` (partial escape + SROA) | **Keep/Extend** | Path-sensitive partial escape + materialization maps verified | Phase 7 (T4) gate |
| 14 | PEO regalloc | `src/ssa/braun.rs` + `src/backend/x86_64.rs` | x86_64.rs | 0 spills fib/mandelbrot; χ>pool spills inherent (nbody/spectral/fannkuch) | Backend-owned RA (LLVM/Cranelift) | **Keep/Benchmark** | LLVM/Cranelift RA ≥ PEO on JX workloads | Phase 5 gate |
| 15 | x86-64 backend | `src/backend/x86_64.rs` (14772 ln) | spp_bridge, tiers, gc | 5 kernels, SPP speedups, PEO | LLVM primary | **Keep temporarily** | LLVM vertical slice passes differential tests; LLVM ≥ x86-64 on Float64Array loop | Phase 5 gate |
| 16 | ELF emitter | `src/backend/elf.rs` (607 ln) | x86_64.rs | elf tests | LLVM/Cranelift object emission (`object` crate) | **Replace** | Artifact validation + relocations pass | Phase 5 gate |
| 17 | perfmap | `src/backend/perfmap.rs` (118 ln) | elf.rs | — | debug metadata (gimli DWARF) | **Replace** | Debug/unwind parity | Phase 5 gate |
| 18 | C runtime helpers | `src/backend/runtime.c` (1566 ln) | x86_64.rs | strings 177, collections 177 | `src/runtime/` canonical semantic helpers | **Keep/Refactor** | Helpers are the single semantic authority for VM + native | Phase 3 gate |
| 19 | Tier dispatcher | `src/tiers/dispatch.rs` (1663 ln) + `t1_speculative.rs` (5482) + `t2_pic.rs` (4518) + `t3_fallback.rs` (1337) | backend, ic, ir/guards | 734 tests; resumer + trap table built | Dual-path dispatcher (JX-VM + JX-Metal) | **Refactor** | Dispatches to JX-VM + JX-Metal; execution paths ≠ compilation tiers | Phase 1 gate |
| 20 | Deopt resumer | `src/tiers/dispatch.rs` | ir/guards.rs | deopt bridge done (reports.md §1.4) | `vm/continuation.rs` full continuation model | **Keep/Generalize** | Precise continuation reconstruction generic↔Metal | Phase 3 gate |
| 21 | Real-shape ICs | `src/ic/full_ic.rs` (1324 ln) | ir/shapes.rs | 8 real-object tests + 650 lib | `ic/vm_ic.rs` bounded mono/poly/mega + feedback vectors | **Keep/Extend** | Feedback vectors bounded/reclaimable; IC entry ≠ certificate | Phase 2 gate |
| 22 | Generational GC | `src/gc/generational.rs` (2897 ln) | runtime, tiers | nursery ~4.3µs, incremental <1ms (~160µs), cycle-no-leak proven | Precise GC + stack maps + safepoints | **Extend** | Precise roots + stack maps + safepoints; GC stress passes | Phase 2/3 gate |
| 23 | SPP bridge | `src/spp_bridge.rs` (5823 ln) | x86_64.rs | 1.72x–34x vectorization; `JX_SPP_OFF=1` byte-identical on 5 kernels | SPP adapter (`spp/adapter/`) | **Keep until adapter works** | Adapter verified + SPP output passes JX verifier | Phase 8 gate |
| 24 | T0 runtime (eval/Function) | `src/dynamic/t0_runtime.rs` (945 ln) | lower, backend | eval matches node on verified cases; 101/106 `with` differential | `vm/eval.rs` targeting bytecode compiler | **Adapt** | VM eval working; direct-eval scope capture complete | Phase 3 gate |
| 25 | Dynamic: with/proxy/proto/codecache | `src/dynamic/{with_scope,proxy_ops,proto_invalid,recompile,code_cache}.rs` | t0_runtime | with 101/106 vs node; Proxy parse-only | vm/ semantic helpers + modules | **Refactor** | Proxy/Reflect lowering + host helpers + ICs | Phase 2 gate |
| 26 | PGO drift | `src/pgo/drift.rs` (489 ln) | tiers | — | bounded feedback vectors (not proofs) | **Refactor** | Feedback labeled non-semantic; never erases guards (invariant 5) | Phase 9 gate |
| 27 | Structural verifier | `src/verify.rs` (435 ln) | ir/ | audit tests | `vm/verify.rs` (bytecode) + `verify/` (PC-SSA) | **Evolve** | Malformed bytecode/proofs rejected | Phase 1/4 gates |
| 28 | Reference interpreter | `src/reference/interpreter.rs` (1359 ln) | frontend | differential oracle | differential test oracle | **Reuse** | Stays as test oracle, never production path | Never |
| 29 | Region arena | `src/region/arena.rs` (441 ln) | — | — | bumpalo per-compilation arenas | **Reuse** | Never the managed JS heap (FINAL.md §15.1) | Never |
| 30 | FFI | `src/ffi.rs` (2222 ln) | backend | ffi_abi tests | host ABI layer | **Keep** | W^X + artifact validation rules | Phase 9 gate |
| 31 | Driver | `src/bin/jx.rs` (2550 ln) | all | e2e, final_net | dual-path driver | **Refactor** | T0→T1→T2→PIC becomes JX-VM + JX-Metal dispatch | Phase 1 gate |
| 32 | e2e harness | `src/e2e.rs` (233 ln) | bin | e2e tests | tests/ harness | **Reuse** | — | Never |

## Deletion policy

1. **Nothing in this matrix is deleted in Phase 0–3.** Earliest deletion gates: parser/lexer
   Phase 1, lowering Phase 2, x86-64/ELF Phase 5, SPP bridge Phase 8.
2. Every deletion requires: migration matrix row approved + replacement acceptance criteria
   met + gate passed + checkpoint backup (`/tmp/opencode/backup-phase-<N>/`).
3. The 5 kernel checksums (fib=832040, mandelbrot=97350000, spectral=0, fannkuch=-29539,
   nbody=-5902) must remain invariant across every migration step (AGENTS.md §4.3).
