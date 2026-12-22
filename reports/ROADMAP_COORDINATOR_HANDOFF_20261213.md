# JX OpenCode coordinator handoff — 2026-12-13

## Authoritative files and exact paths

1. **Control/freeze requirements:** `/root/extraction/dataset/BASELINE.md` (equivalent to `/home/azureuser/dataset/BASELINE.md`).
2. **Primary implementation roadmap and agent protocol:** `/root/extraction/dataset/data/ky-jit/ir/AGENTS.md`. This file explicitly identifies itself as the implementation roadmap. There is no confirmed top-level `ROADMAP.md` in this checkout.
3. **Current repository status:** `/root/extraction/dataset/data/ky-jit/ir/STATUS.md` (dated 2026-12-12; source must be inspected for subsequent changes).
4. **Strict Test262 completion-witness release baseline:** `reports/t262_verify/STRICT_BASELINE.md`.
5. **Supplementary, non-controlling 30/60/90-day proposals:** `/mnt/sharedata/worktrack/jx-deep-research-audit-20261204/OPTIMIZATION_ROADMAP.md` (2026-12-04, explicitly proposed research, not launched work).
6. **Astra open correctness evidence:** `/mnt/kyvelix-builds/astra-architecture-continuation/SUPER_ORDER_RECHECK_20261213.md` and `HANDOFF_20261213_EXCLUSIVE.md` if present.

## Objective: large implementation, not repeat planning

Read controlling BASELINE + AGENTS + current files, then execute meaningful production-source changes, tests, and paired release performance work. Keep strict VM semantics authoritative and no AST fallback. Never overwrite current writers or amend unrelated dirty changes. Do not infer that roadmap status written on 2026-11-16 accurately reflects today's source; audit current code.

### Mandatory BASELINE architecture order

- Contracts C1 callback-return, C2 guard recipes, C3 package format, C4 state reconciliation, C5 numeric-kernel semantic acceptance.
- M1 packaged verified bytecode from fresh process; M2 fast ordinary JS and applications; M3 exact native round trip and state maps; M4 competitive release candidate and per-unit artifact reuse; M5 conditional expansion only on measured workload evidence.
- All optimizations require sound semantics, measured paired gates and clean rollback. Do not claim a stage completed based solely on documentation.

### Urgent current tasks (assign by disjoint source ownership)

1. **Correctness / lowering agent:** reproduce `tests/astra_super_order_regression.rs`; Node reports 41 and previously tested VM/Tier-1 returned 121 because `super` method lookup occurred after argument side effects. Fix production evaluation order in `src/lower/semantic_to_bytecode.rs` ONLY after actual current-owner release. Confirm freshly built VM and Tier-1 both return 41; validate getter/Proxy/exception ordering, inherited calls, spreads.
2. **Tier-1 / lexical ABI agent:** guard correct direct native `GetEnvStrict`/`GetEnv` slot reads using VM semantics, separate native direct-hit counters from ordinary lexical cache hits, preserve TDZ, moving-GC roots, closures, eval/with and fallback. Own the smallest unclaimed part of `src/backend/baseline/emitter.rs` and required runtime contract, after handoff.
3. **Feature gate / verification agent:** fix `src/bin/jx.rs` no-default-features references to LLVM-only helpers, verify both feature builds and baseline-native tests; own only CLI Metal sections after owner release. Alternatively, if CLI occupied, own isolated differential fixtures and reproducible gates until released.
4. **Next optimization after correctness:** profile the real Richards guest method-call/property/lexical costs; reduce generic VM helper round-trips with guarded direct native call/property ABI, not artificial benchmark-specific shortcuts. Match identical outputs, binaries, flags and CPU conditions vs strict VM and V8 Jitless.
5. **SPP/UDDP/Metal:** preserve the PC-SSA/MSSA/M0 proof and deopt obligations, no replay of effects, no unsafe shortcut through the verifier; coordinate with existing Metal owners.

### Coordination and resources

- `AGENTS.md` currently mandates **maximum three concurrent agents**, disjoint function/file ownership, source handoff, and no deletion without migration approval. Do not launch four conflicting writing subagents merely because a request mentions four.
- Work directly on `main` in `/root/extraction/dataset/data/ky-jit/ir`; no worktrees, branches, or parallel source copies. All changes must be reviewed against current dirty tree.
- Before expensive builds, inspect actual active Cargo/rustc targets and `df -h /mnt/kyvelix-builds`. The SSD had ample capacity at the handoff inspection, but that is a point-in-time fact, not a reserved build window. Use independent target directories only when required and coordinate compilation.
- Preserve 5 checksums: fib 832040; mandelbrot 97350000; spectral 0; fannkuch -29539; nbody -5902.
- For strict release claims use `reports/t262_verify/STRICT_BASELINE.md`; never count unverified cases, compare unrelated binaries, weaken assertions or silently ignore regressions.
- Produce a compact owner matrix and then **do the implementation**. Deliver exact modified files, observed test outcomes, benchmark counters, hashes, whether merged and remaining blockers. Never claim unrun gates succeeded.

## Start now

1. Read BASELINE / AGENTS / STATUS / strict Test262 ledger and the Astra reproduction.
2. Verify current Git HEAD, dirty tree, active agents' owned code, build resources.
3. Assign up to three non-overlapping subagents with concrete source scope and acceptance tests; block writes only in genuinely occupied functions.
4. Run focused tests and implement the highest-value unblocked production changes immediately.
5. Verify current behavior with freshly compiled executables; integrate only tested owned changes; report complete/incomplete honestly.
