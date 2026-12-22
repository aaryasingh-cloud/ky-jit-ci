# JX/Kyvelix Agent 3 Round 57 — independent source/evidence and disk audit

Date: 2026-11-29 UTC. Scope: read-only review of pinned R9 source and test logs; removal of only the explicitly identified regenerable build targets. No JX source code or frozen Test262 artifacts altered.

## Source/evidence verification
- Source: `/mnt/sharedata/worktrack/agent3-round57-20261129/dispatch-r9-generator-gc`.
- All seven R9 files individually named and hashed in `reports/agent3-round57-frozen-v2-verified-20261129.md` match their SHA-256 in the frozen snapshot.
- R9 strict Test262 pinned executable SHA-256: `61b22d5a65160e62f26652fc2cd4c2b5aa69e3eaee276c5e9a30883c81732087`; matches the reported pinned final candidate, different from the earlier R7 executable `d22833ce14e4f11af95821c8c4321c184cf676d640102570e5d838ef973a0f39`. Never mix these cohorts.
- R9 actual LLVM V2 suite log: **28 passed / 0 failed**. R9 root bridge suite: **9 passed / 0 failed**. LLVM continuation metadata log: **21 passed / 0 failed**.
- R9 Test262 source-pinned ledgers: frozen **1,314/1,314**, relational **364/364**, RegExp **274/274**, original classification **774 pass / 10 fail / 511 unverified**. All four complete and have identical R9 executable identity.
- Agent3 production-evidence JSON seen in this worktrack has a prior R7 checkpoint executable and results; it is not to be substituted for the final R9 pinned CLI evidence.

## Architecture findings
- `src/backend/metal_dispatch.rs` routes verified JX bytecode through a narrow V2 native admission path; rejected paths stay on VM before executing native instructions.
- `src/backend/llvm/native_v2.rs` contains real LLVM scalar segment code, FP-relative spill verification, physical object token checks, and certified generator segments across a single synchronous yield.
- The generator post-yield code uses proven signed i32 addition (`add nsw i32`) on a saved register, with compile-time proof gates; this is **not** arbitrary JS Number arithmetic or general async/generator continuation.
- Native GC roots are safeguarded through existing VM canonical graph traversal, not collector-independent complete native stackmaps; arbitrary derived/interior pointer liveness and exact register-allocation stackmaps remain uncertified.
- The regular general SSA/Metal compiler's C4 transfer scheme is not automatically covered by these V2 subset results. Non-primary-realm native continuation and arbitrary async/finally paths remain restricted.
- Frozen VM-only Test262 gates do not establish full-corpus or hybrid-native compatibility. Current full corpus must be measured separately on a pinned integrated binary.

## Disk cleanup performed, with exact preservation policy
Before: root ext4 469 GiB total, 362 GiB used, 87 GiB available, 81% used.
Removed three inactive Cargo-generated `target` directories (~40 GiB) under:
1. `/mnt/sharedata/cargo-target/agent4-round55-compat-20261129/round57-intl-shadow-v2/target`
2. `/mnt/sharedata/cargo-target/agent4-round55-compat-20261129/round57-full-reuse-r56-shadow/target`
3. `/mnt/sharedata/cargo-target/agent2-round57/reconciled/snapshot/target`

Removed 193 (>2h old) regenerable `jx-ir` build output directories in `/mnt/temp/cargo-target/debug/build/jx-ir`, after verifying no Cargo/Rustc process targeted that tree. Active fresh and recent output retained.
After: root ext4 469 GiB total, ~272 GiB used, ~177–178 GiB available, **61% used**. Approximately 90 GiB net reclaimed; live builds may immediately regenerate cache space.
Preserved: Agent2 and Agent4 source snapshots; the complete R9 pinned source tree, build/test logs, hashes and Test262 ledgers, pinned VM binary, the separate unfinished older Round55 Test262 process and its files, active /mnt/sharedata/cargo-target/vm-compat-recovery-20261129 build, OpenCode and LiteLLM.

## Next engineering gates
1. Establish production SSA to post-register-allocation V2 continuations and independently certified root maps for all live JS reference types; never replay native effects.
2. Extend compiled generator body beyond closed-world one-yield, with abrupt completion, finally, callbacks, nested realms and general async suspension; maintain fail-closed admission.
3. Pin a single integrated Agent2 Round62 + Agent3 R9 source snapshot and verify it against full Test262 VM-only and hybrid tiers plus GC and numerical performance under controlled VPS load.
4. Keep result provenance explicit: R7, R9 and Round62 binaries must not be mixed.
