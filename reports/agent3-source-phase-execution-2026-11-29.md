# Agent 3 — Source-phase module grammar and execution boundary

**Date:** 2026-11-29. This is an active implementation and regression record for the existing JX-VM, not a statement of complete ECMAScript source-phase support.

## What changed

- `src/frontend/ast.rs` — adds a dedicated `ImportClause::Source(local)` form. It is distinct from default and namespace bindings.
- `src/frontend/parser.rs` — recognizes `import source x from "…"` and `import source from from "…"` while keeping `import source from "…"` and `import source, {n} from "…"` ordinary default-import syntax. Source bindings now enter the same lexical name/duplicate-binding checks.
- `src/lower/semantic_to_bytecode.rs` — explicitly marks source-phase modules unsupported by the generic linked lowerer until the correct ModuleSource runtime representation exists.
- `src/vm/modules.rs` — the existing registry rejects source-phase imports with typed local-host `GraphLoadError::HostResolution` (`TypeError`), **not** a parser `SyntaxError`. Invalid static import attribute keys retain their higher-priority resolution-SyntaxError classification. Graph extension still rolls back atomically.
- `src/reference/interpreter/module_runtime.rs` — one explicit refusal arm keeps the reference path exhaustive without duplicating ModuleSource implementations.
- No new VM, AST execution fallback, relaxed verifier checks, or undocumented ModuleSource imitation.

## Frozen tests and original defects

- New targeted suite: `tests/agent3_source_phase_host.rs` (**12 tests**, 12/12 passed on fresh Cargo and frozen binary; before: 4 pass / 8 fail).
- Prior Agent 3 suites on this frozen binary: dynamic import arguments 13/13, dynamic host resolution 7/7, Script import options 2/2, linked module loader 55/55.
- **Combined targeted existing-JX-VM evidence: 89/89**, with strict VM-tier entry and completion checks in the executable suites.
- Strict Test262 source-phase targeted replay of the eight previously failing module-code scenarios: old **0 pass / 8 fail**, current **2 pass / 6 fail**. Both recoveries are `source-phase-import/import-source.js` (default and strict). The six positive `ModuleSource` cases still fail correctly and are not called supported.
- Strict import-attribute replay (**44 scenarios**) unchanged at 22 pass / 16 fail / 6 unverified, zero losses.
- Strict dynamic-import assignment replay (**54 scenarios**) unchanged at 37 pass / 15 fail / 2 unverified, zero losses.

## Immutable binary and evidence locations

- Pinned binary: `/mnt/sharedata/worktrack/agent3-host-resolution-20261129/jx-source-phase-integrated`
- Binary SHA-256: `042c7a1a675de5300b3a9cc35842d89f8e38b3a2b8e1030beceffba36eeb82a5`
- Targeted strict runner: `reports/agent3_source_phase_replay.py`.
- `source-phase-targeted-before`, `source-phase-targeted-after`, and `source-phase-targeted-transition-audit.json` in `/mnt/sharedata/worktrack/agent3-host-resolution-20261129/`.
- Additional replay records: `import-attributes-source-phase-after`, `assignment-source-phase-after` and matching transition-audit JSON files.
- Repomix: `repomix-source-phase-full.md`, eight-file current subsystem context (125,650 tokens; security scan clean).
- Source edits were hash-guarded against concurrent changes. Exact snapshots were retained as `pre-source-phase-*.rs`. No concurrent files were overwritten wholesale.

## Remaining execution gaps

The VM deliberately does not synthesize the `AbstractModuleSource` class or source-phase objects. Correct support requires shared runtime object identity, host module-source availability, namespace access/resolve semantics and re-exports. The dynamic-import callback fast path still gates resumable guest `ToPrimitive` / getter / Proxy traps; silent side-effect skipping is prohibited.

## Full module-code replay

Full 1,197-scenario strict module-code campaign is complete on the new pinned binary:
- **690 verified passes, 6 fails, 501 unverified** (previous **688 passes, 8 fails, 501 unverified**).
- Exactly **688 pass→pass**, **2 fail→pass**, **6 fail→fail**, **501 unverified→unverified**. **Zero losses**; same source and compiled hashes for all 1,197 scenarios.
- Complete immutable ledgers: `module-source-phase-after/rows.json`, `summary.json` and `exact-transition-audit.json`.
- This is a **module-code-only** compatibility rate; do not add passes from the separate import-attributes or assignment-expression Test262 families.
- Unverified classes remain separate: 424 sync tests with asynchronous side effects not independently certified, and 77 module-error phase cases needing stronger phase witnesses. Tests were not relabeled as passes.
