# Agent 2 Round 54: Canonical ToPrimitive and Realm ABI Boundary
Date: 2026-11-29 UTC. Source integration under verification. Metal and real realms NOT certified.

CANONICAL ALGORITHM
runtime/coercion.rs exports PrimitiveHint, PrimitiveLookup, primitive_lookup(hint,stage), primitive_lookup_key(step), primitive_hint_name(hint).
Number/Default: Symbol.toPrimitive, valueOf, toString. String: Symbol.toPrimitive, toString, valueOf. Symbol.toPrimitive non-nullish noncallable throws; callable returning object throws; ordinary fallback skips noncallable methods and continues when a callback returns an object.
Existing RegExp/Temporal key conversion and relational path now share this ordered pure table.

VM AGENT3 GUEST-CALL INTERFACE
The JX-VM ReflectContinuation::Relational phase records both operands, op, next side, stage and getter/call distinction. Existing vm_get_until_proxy, reflect_suboperation, reflect_callback and resume_reflect perform actual guest effects and preserve original receiver identity. Both operands are traced and remapped during moving GC. The bytecode instruction only advances on final Boolean delivery; callbacks are never invoked twice.
A Value is either Normal, original Throw, or Suspend through the existing VM mechanisms. No AST fallback.
Agent3 still owns the complete general guest-call, exception and continuation infrastructure; this new integration covers observable relational coercion only, not all other supported operator families.

METAL PROPOSED ABI, NOT IMPLEMENTED:
canonical rooted Value + heap/realm identity + PrimitiveHint + saved VM continuation -> Normal(primitive Value), Throw(original Value), or Suspend(phase token). Pinned CanonicalRoot required at GC safepoints; ScopedObjectId is borrowed and not a root. Agent1 owns heap/GC; Agent3 owns callback/resume; Agent2 owns semantic plan. RuntimeContext raw storage is not observable ECMAScript Get/Set.

GENUINE CROSS-REALM BLOCKER:
Nine RegExp cross-realm source files in default and strict mode need two genuinely independent realm intrinsic tables, different RegExp.prototype and TypeError constructors, and cross-realm functions that retain their home realm, plus canonical rooted references and host createRealm with independent eval. The VM currently has only one builtin_protos HashMap and no callable realm identity. Reference AST createRealm aliases the original global; that shortcut is non-conforming and cannot be migrated.
Strict Test262 host intentionally declares createRealm unsupported. Do not weaken that gate. Independent Node vm.createContext oracle 18/18 only describes the required behavior, NOT JX compliance.

Frozen source/binary acceptance and Rust/Node exact-match campaigns are documented in Round53. Additional 364 relational scenarios baseline 324 pass / 40 fail / 0 unverified. Full 1314 and accepted padding/trim/RegExp/Reflect cohorts must be replayed on a newly frozen binary before credit.
