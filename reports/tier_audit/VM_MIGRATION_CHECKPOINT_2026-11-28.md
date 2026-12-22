# VM migration checkpoint — 2026-11-28

Independent verification only; no engine files changed.

Frozen debug binary: `32fa5466c0ab07db62ab03c59ace03bd1286aa78ae4177338e0b5ba095f38dfd`.
Replay output: `/mnt/temp/jx-vm-tier-replay-20261128-150942`.
Same prior 92 scenarios, one-second timeout, two workers. 41 pass (33 VM execution, 8 frontend parse negatives), 51 fail, zero unverified. No status transitions. The binary is not a fresh build of current agent edits; this is a sample, not a full compatibility estimate.

## Failure clusters (diagnostic symptoms, not established causes)

45 failures recorded VM entry; six rejected before entry. Undefined-call and uncaught-exception errors need root-cause investigation, not automatic assignment to built-ins.

### 20 — jx: vm: TypeError: Undefined is not a function

- `test/built-ins/Temporal/PlainDateTime/prototype/calendarId/basic.js [default]`
- `test/built-ins/Temporal/PlainDateTime/prototype/calendarId/basic.js [strict mode]`
- `test/built-ins/String/prototype/padStart/normal-operation.js [default]`
- `test/built-ins/String/prototype/padStart/normal-operation.js [strict mode]`
- `test/staging/sm/Iterator/prototype/find/short-circuit-on-match.js [default]`
- `test/staging/sm/Iterator/prototype/find/short-circuit-on-match.js [strict mode]`
- `test/built-ins/TypedArrayConstructors/ctors-bigint/object-arg/use-default-proto-if-custom-proto-is-not-object.js [default]`
- `test/built-ins/TypedArrayConstructors/ctors-bigint/object-arg/use-default-proto-if-custom-proto-is-not-object.js [strict mode]`
- `test/intl402/Temporal/PlainDateTime/prototype/add/era-boundary-ethiopic.js [default]`
- `test/intl402/Temporal/PlainDateTime/prototype/add/era-boundary-ethiopic.js [strict mode]`
- `test/built-ins/Object/preventExtensions/15.2.3.10-3-11.js [default]`
- `test/built-ins/Object/preventExtensions/15.2.3.10-3-11.js [strict mode]`
- `test/built-ins/Temporal/PlainYearMonth/compare/argument-string-with-utc-designator.js [default]`
- `test/built-ins/Temporal/PlainYearMonth/compare/argument-string-with-utc-designator.js [strict mode]`
- `test/built-ins/RegExp/named-groups/duplicate-names-test.js [default]`
- `test/built-ins/RegExp/named-groups/duplicate-names-test.js [strict mode]`
- `test/built-ins/Object/defineProperties/15.2.3.7-5-b-76.js [default]`
- `test/built-ins/Object/defineProperties/15.2.3.7-5-b-76.js [strict mode]`
- `test/built-ins/Atomics/and/immutable-buffer.js [default]`
- `test/built-ins/Atomics/and/immutable-buffer.js [strict mode]`

### 9 — jx: vm: Error: uncaught exception

- `test/built-ins/Object/prototype/valueOf/15.2.4.4-2.js [default]`
- `test/built-ins/Object/prototype/valueOf/15.2.4.4-2.js [strict mode]`
- `test/built-ins/Function/prototype/Symbol.hasInstance/value-get-prototype-of-err.js [default]`
- `test/built-ins/Function/prototype/Symbol.hasInstance/value-get-prototype-of-err.js [strict mode]`
- `test/annexB/language/eval-code/indirect/global-if-decl-else-decl-a-eval-global-existing-fn-update.js [default]`
- `test/built-ins/Array/prototype/slice/create-species-poisoned.js [default]`
- `test/built-ins/Array/prototype/slice/create-species-poisoned.js [strict mode]`
- `test/built-ins/Object/create/15.2.3.5-4-282.js [default]`
- `test/built-ins/Object/create/15.2.3.5-4-282.js [strict mode]`

### 4 — jx: vm: TypeError: get_prop of Undefined: cannot read property of null/undefined

- `test/built-ins/SharedArrayBuffer/prototype/byteLength/name.js [default]`
- `test/built-ins/SharedArrayBuffer/prototype/byteLength/name.js [strict mode]`
- `test/built-ins/GeneratorPrototype/return/name.js [default]`
- `test/built-ins/GeneratorPrototype/return/name.js [strict mode]`

### 4 — missing_or_duplicate_async_completion

- `test/built-ins/Promise/any/iter-returns-undefined-reject.js [default]`
- `test/built-ins/Promise/any/iter-returns-undefined-reject.js [strict mode]`
- `test/built-ins/Promise/allSettled/reject-ignored-deferred.js [default]`
- `test/built-ins/Promise/allSettled/reject-ignored-deferred.js [strict mode]`

### 2 — jx: vm: nested function `acceptMappers` captures local `subs` — not lowered (clean refusal)

- `test/intl402/NumberFormat/prototype/formatToParts/significant-digits-rounding-magnitude-en-US.js [default]`
- `test/intl402/NumberFormat/prototype/formatToParts/significant-digits-rounding-magnitude-en-US.js [strict mode]`

### 2 — jx: vm: await using declarations are not supported by the bytecode lowering

- `test/language/statements/await-using/Symbol.asyncDispose-method-called-with-correct-this.js [default]`
- `test/language/statements/await-using/Symbol.asyncDispose-method-called-with-correct-this.js [strict mode]`

### 2 — jx: vm: TypeError: ZonedDateTime property bag requires date fields

- `test/intl402/Temporal/ZonedDateTime/prototype/until/era-boundary-islamic-umalqura.js [default]`
- `test/intl402/Temporal/ZonedDateTime/prototype/until/era-boundary-islamic-umalqura.js [strict mode]`

### 2 — jx: vm: ReferenceError: ﷒ is not defined

- `test/intl402/Temporal/PlainDate/prototype/with/basic-islamic-umalqura.js [default]`
- `test/intl402/Temporal/PlainDate/prototype/with/basic-islamic-umalqura.js [strict mode]`

### 2 — jx: vm: TypeError: Object.getOwnPropertyDescriptor on non-object: BuiltinMethod { receiver: Null, method: "Math.sqrt" }

- `test/built-ins/Math/sqrt/name.js [default]`
- `test/built-ins/Math/sqrt/name.js [strict mode]`

### 2 — jx: vm: ToNumber of Object(ObjectRef(135)) unsupported in Phase 2 skeleton

- `test/built-ins/Array/prototype/indexOf/15.4.4.14-9-a-6.js [default]`
- `test/built-ins/Array/prototype/indexOf/15.4.4.14-9-a-6.js [strict mode]`

### 2 — jx: vm: async iteration requires suspension

- `test/language/statements/for-await-of/async-gen-dstr-let-ary-ptrn-elem-ary-elem-iter.js [default]`
- `test/language/statements/for-await-of/async-gen-dstr-let-ary-ptrn-elem-ary-elem-iter.js [strict mode]`

## Suggested handoff

- Agent 1: investigate Object.getOwnPropertyDescriptor on builtin function values and object ToNumber.
- Agent 2: investigate missing builtin dispatch, SharedArrayBuffer and Temporal/Intl property-bag behavior; coordinate object conversion with Agent 1.
- Agent 3: investigate lexical captures, async completion, await using, async iteration, and synthetic identifier resolution.
- Main integrator: replay the same ledger after a fresh build and inspect all regressions before promotion.

The replay tool pins the binary and hashes selected source files and harness files. It is not a complete immutable module-dependency snapshot; module linkage and host limitations remain those of trusted_verify.py. No extrapolation to the full Test262 corpus.
