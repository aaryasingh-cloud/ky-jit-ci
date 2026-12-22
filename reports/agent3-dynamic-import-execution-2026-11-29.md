# Agent 3 — Dynamic-import execution and verified bytecode regression

**Date:** 2026-11-29. This is an active implementation report for the existing register-based JX-VM, not a production/ECMAScript-completeness certification.

## Frozen VM executable and integrity
- Candidate: `/mnt/sharedata/worktrack/agent3-host-resolution-20261129/jx-import-options-verified`
- Candidate SHA-256: `a64bf7ff8159e9fab17df11231330800fbfeeb2a09b89e884052865beec633db`
- Module source `src/vm/modules.rs`: `a03e57164d6cef5283db70300f3dc45b44037baaf7caeffabf14831bb7b52a23`
- VM source `src/vm/interpreter.rs`: `0c34af9bda79e9f078893f0bfe806bf27f9b32dc5e731a07db7edda229963e39`
- Full source/compiler integrity across all concurrently changing files is not implied by these two hashes; frozen executable is tested as an immutable artifact. Detailed manifests at `/mnt/sharedata/worktrack/agent3-host-resolution-20261129/source-build-evidence.json`.

## Implementation in canonical VM only
- Local host resolution errors (missing nested dependencies, bare specifiers, invalid reads, directories, symbolic link cycles) now propagate as catchable dynamic-import promise rejection. Static linking does not masquerade as a syntax negative; partial graph extensions rollback.
- `module_cached_import` supports primitive module specifier coercion, Symbol failures, BigInt primitive representation, empty/undefined options, empty attribute bags, and properly rejected bad option types/values. These are all **promise** failures, not synchronous throws.
- An observable options getter, inherited accessor, or Proxy requires the VM's verified resumable guest-call interface; the current path fails closed, never skips the getter or invents success. This is an intentional, known compatibility gap, **not** a passing ECMAScript implementation.
- Existing module scheduler handles repeated imports of a pending top-level-await module (two independently recovered module-code scenarios). No separate VM/AST interpreter fallback or bytecode ABI change.

## Executable verification
- Agent 3 module loader integration: **55/55**, against pinned executable.
- New import option/argument regression: **13/13** (including two *safety-refusal* controls), against pinned executable.
- New Script import FIFO/options: **2/2**, against pinned executable.
- Dynamic host errors: **7/7**, against pinned executable.
- Registry/transaction tests: **27/27** from a separately compiled canonical registry source check.
- The 55/13/2/7 suites are compiled as standard Rust `#[test]` programs with `CARGO_BIN_EXE_jx` pinned to the executable. An ordinary Cargo replay of those same tests is a separate admission check (see `official-cargo-targeted-tests.log` when complete).

## Strict Test262
- **Module-code**: previous 688/1,197 verified passes, 8 fails, 501 officially unverified; current frozen candidate **688/1,197 verified passes, 8 fails, 501 unverified**. Exactly 688 pass→pass, 8 fail→fail, 501 unverified→unverified; zero losses and zero source/compiled digest mismatches.
- The two prior module recoveries are `top-level-await/dynamic-import-of-waiting-module.js`, default and strict scenarios, from 686/10/501 baseline.
- **Assignment-expression dynamic imports** (separate 54-scenario strict campaign): old and new **37 pass, 15 fail, 2 unverified**. Exactly 37 pass→pass, 15 fail→fail, 2 unverified→unverified, same test source hashes. Results in `assignment-before`, `assignment-after`, `assignment-transitions.json`; no regression.
- **Import attributes** (separate 44-scenario strict campaign): old 3 pass/37 fail/4 unverified → **22 pass/16 fail/6 unverified**. Exactly **19 fail→pass**, 2 fail→unverified (async effects lack certification), 3 pass→pass. Both campaigns used 8 strict VM tier controls, original/trusted witness checks and test/harness/binary digests. Do not add attribute passes to module-code count: different corpus families.
- Remaining 16 attribute failures: callback getter dispatch, Proxy ownKeys/get traps, object specifier ToPrimitive/exception identity, unsupported text-module host semantics. The 8 module-code failures require source-phase module execution and a supported ModuleSource host model.

## Reproducibility
- Workspace: `/mnt/sharedata/worktrack/agent3-host-resolution-20261129/`.
- Attributes old/new ledgers: `import-attributes-baseline`, `import-attributes-after`, `import-attributes-transitions.json`.
- Module-code old/new ledgers: `module-integrated-0546`, `module-import-options-after`, `module-import-options-after/exact-transition-audit.json`.
- Assignment strict runner: `reports/agent3_dynamic_import_assignment_replay.py`.
- Exact tests: `tests/agent3_dynamic_host_resolution.rs`, `tests/agent3_dynamic_import_arguments.rs`, `tests/agent3_script_import_options.rs`, and added registry test in `tests/agent3_module_extension.rs`.
- Strict attributes runner: `reports/agent3_dynamic_import_attributes_replay.py`.
- Repomix context: `repomix-import-context.md` (40,388 tokens, seven files).
- No runtime patch squashing or concurrent source replacement performed; backups of touched modules and interpreter are preserved in workspace.

## Unfinished work
Full `ToPrimitive`/getter/Proxy guest-call continuation, ModuleSource host integrations, text imports, all unverified evidence improvements and current release/JX-Metal verification remain open. Preview and VM evidence cannot certify JX-Metal behavior. No numeric benchmark claim from debug builds.
