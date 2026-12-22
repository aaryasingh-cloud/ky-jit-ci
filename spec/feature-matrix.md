# Supported ECMAScript Feature Matrix

- **Matrix ID / version**: `JX-ES-2025.1` (declared subset of ECMAScript 2025)
- **Status**: Phase 0 contract — frozen for Phase 1 scope; changes require a new matrix version
- **Authority**: FINAL.md §2.1 ("Syntax support does not imply semantic support"), §3.2, §4.5
- **Current-state source**: `reports.md` §3 (language feature matrix, 2026-11-06)

Rule: every accepted syntax form must have defined bytecode/runtime behavior (FINAL.md §2.1).
Anything not listed as Supported is **outside the declared profile** and must either execute
through a correct generic semantic operation or be cleanly rejected — never silently
approximated (invariant 14).

## Legend

| Column | Meaning |
|--------|---------|
| Syntax | Parser accepts the form |
| Current | Behavior in the existing single-tier JIT today |
| JX-VM target | Behavior required in the generic bytecode path (Phase 1–2) |
| Metal target | Eligibility for the verified native path |

## 1. Core language

| Feature | Syntax | Current | JX-VM target | Metal target |
|---------|--------|---------|--------------|--------------|
| Arithmetic / comparison / equality / bitwise / shifts | ✓ | ✓ executes (strict JS semantics, verified) | ✓ bytecode + semantic helpers | T1 after ExactInteger/IntRange facts |
| Control flow (if/while/for/for-in/for-of/switch/try) | ✓ | ✓ | ✓ | blocks/loops as regions |
| Functions, closures, `this`, `arguments`, `super` | ✓ | ✓ | ✓ | T3 call-target specialization |
| `var`/`let`/`const`, lexical scope | ✓ | ✓ | ✓ lexical environments in frames | — |
| Objects: literal, property get/set/delete, prototypes, descriptors | ✓ | ✓ | ✓ | T2 shape-guarded direct offset |
| Arrays: indexing, holes, length, element kinds | ✓ | ✓ (OOB-read = undefined/NaN/falsy matching node) | ✓ | T1 typed-memory only for typed arrays; ordinary arrays need separate proof package |
| Classes | ✓ | ✓ (tests/classes.rs) | ✓ | T2/T3 |
| Strings: concat, indexing, comparison, truthiness | ✓ | ✓ (Latin1 + UTF16 promotion, 4 host helpers) | ✓ UTF-16 code-unit semantics | helper fast paths only |
| Template literals, destructuring | ✓ | ✓ | ✓ | — |

## 2. Dynamic features

| Feature | Syntax | Current | JX-VM target | Metal target |
|---------|--------|---------|--------------|--------------|
| `eval` (literal + runtime string) | ✓ | ✓ via `FID_EVAL_COMPILE` → T0 native | ✓ bytecode eval in `vm/eval.rs`; direct-eval scope capture required | no — stays generic |
| `Function` constructor | ✓ | ✓ compiles + dedups | ✓ same, via code cache | no |
| `with` statement | ✓ | ✓ 101/106 differential cases match node | ✓ `with_scope` semantics | no |
| `Proxy` / `Reflect` | ✓ parse-only | clean reject at lowering | ✓ full lowering via host helpers + ICs (Phase 2) | no — exotic internal methods stay generic |
| `WeakMap` / `WeakSet` | ✗ | not supported (needs ephemeron GC) | Phase 2+ after ephemeron GC | no |

## 3. Built-ins (declared subset)

| Built-in | Current | JX-VM target |
|----------|---------|--------------|
| String, Number, Math | ✓ | ✓ canonical semantic helpers |
| Array (incl. iteration methods) | ✓ | ✓ |
| Object | ✓ | ✓ |
| Map / Set (specialized i32/string/object tables) | ✓ | ✓ |
| JSON | ✓ | ✓ |
| BigInt | partial | ✓ exact arbitrary-precision semantics; no wrapping machine ops (FINAL.md §5.4) |
| RegExp | partial | ✓ via `regress` candidate behind JX wrapper, validated on Test262 RegExp corpus (FINAL.md §15.2) |
| Promise / async / await | ✗ | Phase 2: promise reactions, await/resume, microtask primitives |
| Generators (`yield`) | ✗ | Phase 2: resumable generator state |
| ArrayBuffer / TypedArray / DataView | partial (Float64Array loops via SPP) | ✓ distinct categories per FINAL.md §4.4; resizable AB, SAB, Atomics modeled |
| Intl | ✗ | optional modular data, not in minimal runtime |

## 4. Modules

| Feature | Current | JX-VM target |
|---------|---------|--------------|
| Module records, imports/exports, linking, evaluation order | ✗ | Phase 2 `vm/modules.rs`; world declarations per `world-format.md` |

## 5. Explicitly out of profile (JX-ES-2025.1)

- Proxies/Reflect execution until Phase 2 lowering lands (parse-only today)
- WeakMap/WeakSet (ephemeron GC prerequisite)
- Full async/generator semantics (Phase 2)
- Intl locale data in minimal runtime
- Any feature not listed above: clean reject or generic helper, never approximation

## 6. Versioning rule

The parser, semantic analyzer and this matrix are versioned together (FINAL.md §2.1).
A syntax addition without a bytecode/runtime contract is a matrix violation and blocks
the Phase 1 gate.
