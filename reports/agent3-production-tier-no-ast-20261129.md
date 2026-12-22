# Agent 3 — Production Hybrid Tier AST-Fallback Elimination (2026-11-29)

## Mandatory contract / architecture
Owner: Agent 3, CLI native-to-generic execution policy. Read complete FINAL(2).md, BASELINE.md, pc_ssa.md, WORKTRACK.md, AGENTS.md. Shared runtime, object model, GC, PC-SSA and existing JX-VM are unchanged. No new interpreter/compiler tier.
Touches source `src/bin/jx.rs`, adds `tests/agent3_cli_no_ast_fallback.rs`.
Source snapshots: `/mnt/sharedata/worktrack/agent3-host-resolution-20261129/cli-ast-fallback-r7/jx.rs.before`.

## Pre-change defect and reproduced baseline
- On frozen R5 executable SHA256 `489f11b5639a62c9224af2c3c0863d99b884f681f7bc06705f7ff1300d9c9f5c`, hybrid execution entered the **AST interpreter** after native lowering refusal on seven reproducible scripts (optional chain, object-rest destructuring, async function, BigInt, try/throw, generator, RegExp). The existing verified VM-only path successfully executed **all seven**. Evidence: `cli-ast-fallback-r7/pre-*.{out,err}` and `vm-*.{out,err}`.
- After successful legacy native code entry, runtime traps caused complete program re-execution under the reference AST interpreter (or VM if that failed), which could repeat already observable callbacks, host calls, mutations or output. A special constant-assignment trap already refused replay but incorrectly suppressed an earlier buffered print.
- A missing native function entry after compilation was also routed to AST rather than verified VM.
- This violates FINAL(2).md §§0, 3, 13 and 19; VM-only itself did not silently invoke the AST walker.

## Production change
- When SSA/native lowering declines before guest execution: use existing `native_declined` to route to verified VM. Keep explicit Metal-only/native-only refusal.
- When a compiled function entry is unavailable before guest execution: route to verified VM, not AST.
- When native code has executed and raised a trap: **never restart the program** on either AST or VM unless a precise post-effect continuation exists. Current driver lacks this state map, so emit completed buffered output only once and report the original const-assignment / eval error or an explicit unsupported native-trap diagnostic. No guest side effect is replayed.
- Keep `reference::interpreter::Interpreter::new()` only under explicit `--tier=reference-only`.
- Preserve LLVM / legacy x86-64 admitted fast paths; do not globally force all hybrid execution into the VM.
- A whole-program replay after a guard failure is not considered an acceptable continuation substitute.

## Input, output, effects and safety
- Input: source program and CLI tier selection. Output: exactly one execution-tier choice with trace evidence. No changes to AST representation, bytecode verifier, GC, runtime ABI or native code emission.
- Pre-entry fallback is free to run VM because no guest effects occurred. Post-entry trap is effectful and must be rejected without second execution. Partial native print effects remain visible exactly once.
- No new dependencies. No benchmark speedup claim.

## Validation
- New integration test: `tests/agent3_cli_no_ast_fallback.rs` checks seven fallback programs, explicit reference-only lane, admitted native fast path, and non-replayed native const-assignment error.
- Isolated pre-change direct probes and VM-only probes stored in `/mnt/sharedata/worktrack/agent3-host-resolution-20261129/cli-ast-fallback-r7/`.
- Fresh Rust integration job queued under the shared pinned target: `cargo test --offline --no-default-features --test agent3_cli_no_ast_fallback`, log `cli-ast-fallback-r7/cargo-cli-test.log`.
- Current source SHA256 `47b6fca51319870130ea352c10a69c4d2a120ee6677e5c26fd2fc29d17868ecd`. Previous source `ba1d4540c39ae14e55eddb92758cb1f3d89390b106dde8e0ef2645187d1ffa86`. Must re-record after concurrent production edits.
- **Test job remains pending until Cargo shared build target is available; do not claim post-change source/executable verification yet.**

## Explicit remaining dependencies
- Native-to-VM transfer after observable effects still needs exact live register/heap-root/effect-phase/exception/iterator/finally metadata and checked bytecode resume. Current CLI rejects native traps rather than incorrectly restarting the program; this may expose unsupported workloads that previously appeared to succeed through AST replay.
- Default VM printing a BigInt currently differs from reference-only host printing (suffix on `print(BigInt)`); test asserts the verified VM's current host format and records the discrepancy rather than claiming user-visible output parity.
- The strict Test262 VM-only baseline is unaffected by this change in routing policy but requires an integrated binary replay before claiming no compatibility regressions.
