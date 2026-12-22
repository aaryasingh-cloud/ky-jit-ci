# Agent 4 — bulk reuse of the earlier interpreter, strict Test262 evidence

Date: 2026-11-29 UTC. **Workstream: Object static methods in the register VM.**

## Goal

Move complete semantic algorithms from the existing `src/reference/interpreter/property_ops.rs` instead of inventing isolated patches per Test262 file. Reuse the common `crate::runtime::object::PropertyDesc` structure and canonical JX VM object/heap/shape functions. Do not execute the reference AST interpreter as a Test262 VM fallback and do not replace newer Agent1/2/3 runtime ownership.

## Frozen before-campaign

Executable `/mnt/sharedata/cargo-target/agent4-round55-compat-20261129/jx-object-primitive-v7`, SHA256 `296a82f0003e6189b4af6ec788b34a32bca8ce56239ba814239162733f5002be`. Strict VM-only official unchanged Test262 harness and source, exact scenario IDs:

| Test262 subtree | Scenarios | Before pass | Before fail |
|---|---:|---:|---:|
| Object/defineProperties | 1,264 | 296 | 968 |
| Object/create | 640 | 248 | 392 |
| Object/hasOwn | 124 | 6 | 118 |
| Object/fromEntries | 50 | 0 | 50 |
| Object/getOwnPropertyDescriptors | 36 | 2 | 34 |
| **Distinct total** | **2,114** | **552** | **1,562** |

Exact per-case before replay: `/mnt/sharedata/cargo-target/agent4-round55-compat-20261129/legacy-object-*-v7-before/`.

## Code migrated in a SINGLE batch

Source `src/reference/interpreter/property_ops.rs`, especially methods `property_descriptor_from` and `property_define_many`, which provide a two-pass `ToPropertyDescriptor` / `ObjectDefineProperties` algorithm. The port lives in the new native VM source module `src/vm/ops_legacy_object.rs` **inside isolated** `/mnt/sharedata/cargo-target/agent4-round55-compat-20261129/legacy-object-batch-shadow-v8`. Owner-review patch `reports/agent4-round55-compat/agent4-legacy-object-bulk-v8.patch`, SHA256 `fcc4f7b7fab4a17709e03f0ec261be547187e1fb95116f8a05d2e63e043b3cc6` is clean-applicable *to the isolated V7 source* and has not been merged into concurrently owned live `src/vm` files.

The imported method set is `Object.defineProperties`, `Object.hasOwn`, `Object.fromEntries`, `Object.getOwnPropertyDescriptors`, and repaired `Object.create` second-argument descriptor application. Object namespace registration and correct function length metadata are included in the same patch. All real object property operations reuse `Interpreter::vm_*` and canonical heap handles; no new physical object store.

The legacy two-phase descriptor validation deliberately rejects unresolved guest accessor / Proxy callback continuations rather than falsely synthesizing successful return values. Custom iterators and `IteratorClose` beyond current VM iterators are not certified and also fail closed. Owner integration must preserve the real guest callback state machine and tested GC rooting.

Independent Node/V8 primitive and descriptor oracle: `reports/agent4-round55-compat/object_bulk_legacy_port_oracle.js` 42/42 reference checks, source SHA256 `c8241484c5be71c6f44caff4e78c93cd82ccb2749ce67f3b0c32f51b284d9887`. Baseline V7 fails at the first check due missing static method.

## Acceptance gates (PENDING until compiled and replayed)

1. Build separate V8 executable with pinned SHA256 and ensure VM tier markers for each result.
2. Replay all **2,114** exact official subtrees against V7 baselines; require no prior pass losses and report pass, fail, unverified separately.
3. Retain frozen strict VM Test262 1,314/1,314 and accepted Agent2 owner cohorts.
4. Replay the earlier Agent4 **2,604** selected scenarios (Atomics 778, String 340, Number 680, Object descriptor 620, Error 186) on the SAME V8 executable to detect regressions.
5. Only credit exact strict VM execution witnesses; do not claim a full-corpus result from the prior pinned 104,193-case campaign while incomplete.

## FINAL VERIFIED V9 — strict VM-only on pinned candidate

The first V8 compile passed the independent 42-check oracle, and recovered **1,358 previously failing exact Test262 cases** from the five targeted subtrees. It had 8 prior-pass regressions in `Object.create` (4 source cases in default+strict), all due the missing guest property-descriptor getter continuation. Do NOT merge or label V8 regression-free.

V9 preserves the previously accepted `Object.create` register-VM getter compatibility behavior only when the new two-phase descriptor validation explicitly reports `descriptor getter requires guest continuation` (before target writes). This is NOT an AST interpreter fallback and is NOT a complete guest callback implementation; it must be replaced by Agent2/3's rooted continuation path. For all callback-free cases the ported earlier-interpreter algorithm remains authoritative. Owner-only incremental patch `agent4-object-create-compat-v9.patch` SHA256 `3b56fce133f06cc6e871514fdd48b6dd90791a3b3d0db8f46ca3f07262781892`.

V9 accepted pinned isolated executable `/mnt/sharedata/cargo-target/agent4-round55-compat-20261129/jx-legacy-object-v9`, SHA256 `746c48036313a1c63068a306ab8606c57cd2bbf93f3b802d33ed0079db624f67`.

V9 versus **one uniform pinned V7 executable** SHA256 `296a82f0003e6189b4af6ec788b34a32bca8ce56239ba814239162733f5002be` on **4,718 disjoint original exact official Test262 scenario IDs**:

- Object.defineProperties 296 -> **1,166 / 1,264** (+870, 0 losses)
- Object.create 248 -> **566 / 640** (+318, 0 losses)
- Object.hasOwn 6 -> **118 / 124** (+112, 0 losses)
- Object.fromEntries 0 -> **30 / 50** (+30, 0 losses)
- Object.getOwnPropertyDescriptors 2 -> **30 / 36** (+28, 0 losses)
- Earlier Agent4 selected 2,604 scenarios unchanged except Object.getOwnPropertyDescriptor 496 -> **498** (+2, 0 losses).
- **TOTAL 4,718: V7 2,138 verified VM passes -> V9 3,498 verified VM passes, +1,360, ZERO prior-pass losses.** The bulk five-method contribution is +1,358; the other +2 are from the original accepted cohort.
- Exact official source and harness hashes, scenario IDs and strict VM tier evidence were compared and checked by `publish_round55_v9_bulk.py`. Every before/after diff is saved under `/mnt/sharedata/cargo-target/agent4-round55-compat-20261129/`.
- Frozen strict VM Test262: **1,314/1,314 pass, 0 fail, 0 unverified**, all 1,314 prior passes preserved.
- Agent2 accepted owner cohorts: relational364/364, Temporal.Instant18/18, pad52/52, trim350/350, Reflect20/20, RegExp selected 256 pass+18 genuine unsupported cross-realm host unverified unchanged.
- Independent Node/V8 oracle `object_bulk_legacy_port_oracle.js` **42/42** reproduced in V9 true VM execution (tier entry/completion witnesses).
- **Single combined V7->V9 owner-review patch** `reports/agent4-round55-compat/agent4-legacy-object-bulk-v9-combined.patch` SHA256 `8e520294cec1b3282cbbe7ef0a031804120745dba4dd57d8ef00038ea14bd6df`, 303 lines, applies cleanly to the isolated V7 snapshot. It also passed `git apply --check` against the current concurrently modified live source, but **has deliberately not been applied to files owned by Agents 2 and 3** under AGENTS.md disjoint-file-ownership rules.
- Machine-verified final selected-scope evidence `ROUND55_VERIFIED_V9_BULK.json` SHA256 `4b2444d4cf92ab5b4840f95860dfaa6ceaa7907a8fb2ed15b26f05de68d6bad3`, claims an isolated VM candidate, **not full Test262, Metal/native, or live production integration**.

The prior wide 104,193-scenario campaign remains ongoing on the earlier *different* pinned binary; its partial status must not be used as V9's overall Test262 compatibility percentage.
