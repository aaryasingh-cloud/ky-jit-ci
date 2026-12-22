# Agent 3 — C1 Native Callback/VM Continuation Fail-Closed Hardening
Date: 2026-11-29

## Architecture and ownership
- Owner: Agent 3. Source: `src/vm/continuation.rs`, `src/vm/callback.rs` only.
- Contracts reviewed: `FINAL(2).md` §§0, 1–4, 12–13, 18–19; `BASELINE.md` C1 / F1–F3; `pc_ssa.md` effect and exceptional-edge model.
- No new VM, heap, object representation, semantic helper family or native compiler. The callback protocol remains an existing shared boundary.
- Source backup and exact before/after SHA-256: `/mnt/sharedata/worktrack/agent3-host-resolution-20261129/continuation-fail-closed-r6/`.

## Confirmed defect before change
- `recheck_assumptions` returned success for ShapeGuard, PrototypeGuard, ArrayKindGuard, StableBackingGuard, InBoundsGuard, CallTargetGuard and WorldVersionGuard without receiving the expected shape, prototype chain, buffer state or version witness.
- A duplicate, equally permissive implementation existed in `src/vm/callback.rs`.
- `build_native_callback_state` packed register indices as `u8`, truncating register indices at 256 despite `Reg=u32`.
- `recheck_deopt_exit` reconstructed a frame without rechecking its declared callback dependencies, and native-state packing could silently lose malformed register/slot entries.
- `resume_after_callback` implicitly wrote only register 0, without verifying the result destination.

## Implementation
1. One fail-closed dependency recheck authority in `vm::continuation`; `vm::callback` delegates to it.
2. The locally checkable NonNullGuard succeeds only with at least one existing, non-null/non-undefined value register. Unsupported guards conservatively return AssumptionInvalidated; EffectGuard never treats establishment-time effect summaries as runtime callback proof.
3. Callback state register indices use `u32` to agree with the existing VM bytecode register ABI.
4. `try_deopt_to_vm` requires an after-instruction callback return, rejects unrepresentable pending-exception payloads and out-of-range live register/slot maps, validates the lexical environment, and rejects invalid reconstructed frames. `recheck_deopt_exit` now calls this checked entry and rechecks dependencies.
5. `resume_after_callback_into` uses an explicit result destination register and rejects invalid destinations without changing frame state. The legacy register-zero helper delegates to it for backward compatibility.

## Exact semantic and state effects
- Unsupported or stale native guards now side-exit conservatively rather than granting a false proof.
- NonNullGuard and effect guard checks are read-only; no observable guest callback is re-executed.
- The reconstructed VM frame retains the existing register/slot/env/PC state (subject to checked structural bounds). No new allocations, pointer representations or write barriers were introduced.
- Before-instruction transfers and pending exceptions require a distinct state protocol; this helper rejects rather than replays observable effects.

## New regressions
- 7 unsupported guard types must deopt; both exported check paths agree.
- Empty, missing and partially invalid non-null proofs must fail.
- Corrupt live register/slot indices, pending exception and incorrect transfer phase must fail.
- Register 300 must be captured/restored without `u8` aliasing to register 44.
- Callback result must reach the exact destination and invalid destinations must leave registers unchanged.
- Deopt exit must reject a non-witnessed ShapeGuard.

## Verification
- Initial integrated Cargo build was blocked by two concurrent errors in `src/verify/escape.rs` outside Agent 3 ownership. That file was subsequently repaired by its owner; no Agent 3 edits were made there.
- Fresh test campaign queued: `cargo test --offline --no-default-features --lib vm::continuation::tests`, `vm::callback::tests`, and `--test metal_continuation`, with `CARGO_TARGET_DIR=/mnt/sharedata/cargo-target`.
- Campaign log: `/mnt/sharedata/worktrack/agent3-host-resolution-20261129/continuation-fail-closed-r6/cargo-r6-after-upstream-fix.log`.
- No current strict Test262 or benchmark score can be inferred from this source edit alone. The preceding pinned R5 executable is a pre-R6 baseline, not R6 validation.

## Unresolved contract boundaries
- This is not full Metal continuation completion: verified bytecode version, exact block/instruction offset bounds, native stack-map reconciliation, virtual-object materialization, realm/host identity and post-callback guard witness metadata still require owners to supply concrete state.
- `deopt_to_vm` remains a backward-compatible unchecked frame reconstruction helper. Native dispatch must call the checked `try_deopt_to_vm` / `recheck_deopt_exit` path; production integration of that call site is not claimed yet.
- Exact exceptional deopt must carry the original thrown guest value through a dedicated completion state; the current checked callback-return helper rejects unsupported pending-exception state.
- Performance gate pending; no throughput/speedup claim. Potential extra deopts for unsupported guards are intentional semantic fallback costs.
- Dependencies added/removed: none.

## Verified R6 unit tests
- Existing Rust VM continuation tests, including six new adversarial cases: 18/18 passed in a fresh integrated Cargo compile, log /mnt/sharedata/worktrack/agent3-host-resolution-20261129/continuation-fail-closed-r6/cargo-r6-after-upstream-fix.log.
- VM callback unit tests: 5/5 passed by executing the same compiled integrated lib-test binary directly with filter vm::callback::tests; test binary SHA256 c58af55ecdb039feed7a04421abdfe527178b70e16226d4ee304ac15167b8f50. Log continuation-fail-closed-r6/pinned-callback-unit-test.log.
- Metal continuation integration test remains a separate pending build; the legacy deopt_to_vm API is not yet production-safe.
