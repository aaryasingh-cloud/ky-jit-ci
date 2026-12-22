# Bytecode Semantic Definitions — JX-VM Register Bytecode

- **Status**: Phase 0 contract (FINAL.md §3.1–3.2, §18 P0)
- **Gate**: every supported bytecode operation has a semantic contract **and** a generic test mapping
- **Encoding rules** (FINAL.md §3.1): compact register-based bytecode; explicit operand
  registers; compact constant/literal pools; explicit basic blocks and branch targets;
  bytecode PC suitable for suspension/continuation; source-location mappings stored
  separately or compressed; explicit exception-handler metadata; explicit call, allocation
  and safepoint markers; versioned encoding + structural verifier.

## 0. Contract fields (required for every opcode)

| Field | Meaning |
|-------|---------|
| Operands | register/constant operands and their required types |
| Result | destination register and result type |
| Effects | observable effects (property writes, calls, host I/O) |
| Exceptions | thrown completions and their types |
| Allocation | whether the op may allocate (GC safepoint) |
| Reentrancy | whether user/host code may run and reenter |
| Suspension | whether the op may suspend (await/yield) |
| Memory effects | reads/writes per the Effects model (`world-format.md` §Effects) |
| Debugger mapping | source mapping / observable state for debuggers |

Semantic authority: every opcode's behavior is defined by exactly one canonical semantic
helper in the JX runtime (FINAL.md §3.3). Bytecode, IC misses, native generic calls and
differential tests all call the same helper. Optimized fast paths may implement a proven
subset inline, but their slow path returns to the canonical helper.

## 1. Opcode families and representative contracts

### 1.1 Values

| Opcode | Operands | Result | Effects | Exceptions | Alloc | Reentrancy | Suspension | Memory | Debugger |
|--------|----------|--------|---------|------------|-------|------------|------------|--------|----------|
| `const r, K` | constant pool idx | r = K | none | none | no | no | no | none | src map |
| `mov rd, rs` | rs | rd = rs | none | none | no | no | no | none | src map |
| `undef rd` / `null rd` / `bool rd, b` | — | primitive | none | none | no | no | no | none | src map |
| `bigint rd, K` / `symbol rd, K` | pool idx | BigInt/Symbol value | none | none | **yes** | no | no | heap alloc | src map |
| `str rd, K` | pool idx | String (Latin1/UTF16) | none | none | **yes** | no | no | heap alloc | src map |

### 1.2 Conversion (exact spec conversions)

| Opcode | Operands | Result | Effects | Exceptions | Alloc | Reentrancy | Suspension | Memory | Debugger |
|--------|----------|--------|---------|------------|-------|------------|------------|--------|----------|
| `to_primitive rd, rs, hint` | rs, hint | primitive | may call `valueOf`/`toString`/`@@toPrimitive` | TypeError | yes | **yes** | no | reads obj, may call user code | src map |
| `to_number rd, rs` | rs | Number | may call to_primitive | TypeError | yes | **yes** | no | as above | src map |
| `to_numeric rd, rs` | rs | Number or BigInt | as above | TypeError | yes | **yes** | no | as above | src map |
| `to_string rd, rs` | rs | String | may call to_primitive | TypeError | yes | **yes** | no | as above | src map |
| `to_boolean rd, rs` | rs | Boolean | none (ToBoolean never throws) | none | no | no | no | none | src map |
| `to_property_key rd, rs` | rs | String/Symbol | may call to_primitive | TypeError | yes | **yes** | no | as above | src map |
| `to_object rd, rs` | rs | Object | none | TypeError (null/undefined) | **yes** | no | no | heap alloc | src map |

### 1.3 Arithmetic / comparison / equality / concat

| Opcode | Operands | Result | Effects | Exceptions | Alloc | Reentrancy | Suspension | Memory | Debugger |
|--------|----------|--------|---------|------------|-------|------------|------------|--------|----------|
| `add rd, ra, rb` | ra, rb | Number/BigInt/String per `+` semantics | string concat allocates; BigInt may throw on mixed | TypeError (BigInt+Number) | yes | **yes** (ToPrimitive on objects) | no | reads operands | src map |
| `sub/mul/div/mod rd, ra, rb` | ra, rb | Number/BigInt | ToPrimitive on objects | TypeError, RangeError (BigInt div by 0) | yes | **yes** | no | reads operands | src map |
| `pow/neg/inc/dec rd, ...` | ... | Number/BigInt | as above | TypeError | yes | **yes** | no | — | src map |
| `bit_and/or/xor/not rd, ra, rb` | ra, rb | Int32/Uint32 per ToInt32/ToUint32 | ToPrimitive | TypeError | no | **yes** | no | reads operands | src map |
| `shl/shr/ushr rd, ra, rb` | ra, rb | Int32/Uint32 shift rules | ToPrimitive | TypeError | no | **yes** | no | — | src map |
| `eq/strict_eq/lt/le/gt/ge rd, ra, rb` | ra, rb | Boolean | abstract equality may call user code | none (equality doesn't throw) | no | **yes** (Abstract Equality) | no | reads operands | src map |
| `instanceof rd, ra, rb` / `in rd, ra, rb` | ra, rb | Boolean | may call `@@hasInstance`, proxy traps | TypeError | no | **yes** | no | reads | src map |

### 1.4 Objects

| Opcode | Operands | Result | Effects | Exceptions | Alloc | Reentrancy | Suspension | Memory | Debugger |
|--------|----------|--------|---------|------------|-------|------------|------------|--------|----------|
| `new_object rd` | — | ordinary object, empty shape | none | none | **yes** (safepoint) | no | no | heap write | src map |
| `get_prop rd, ro, rk` | obj, key | value | getter/proxy trap may run | any (user code) | yes | **yes** | no | reads obj + proto chain | src map, IC slot |
| `set_prop rd, ro, rk, rv` | obj, key, val | bool (strict) | setter/proxy trap, may mutate | any | yes | **yes** | no | writes obj + proto chain | src map, IC slot |
| `del_prop rd, ro, rk` | obj, key | Boolean | proxy trap | any | no | **yes** | no | writes | src map |
| `get_own_prop_descriptor` / `define_prop` / `own_keys` | ... | per spec | traps | any | yes | **yes** | no | reads/writes | src map |
| `get_proto rd, ro` / `set_proto` | obj | proto | proxy trap | TypeError | no | **yes** | no | reads/writes | src map |

### 1.5 Arrays

| Opcode | Operands | Result | Effects | Exceptions | Alloc | Reentrancy | Suspension | Memory | Debugger |
|--------|----------|--------|---------|------------|-------|------------|------------|--------|----------|
| `new_array rd, len` | len | Array, element kind PACKED | none | RangeError | **yes** | no | no | heap write | src map |
| `get_elem rd, ra, ri` | array, index | value or undefined (holes, proto lookup) | getter on proto | any | no | **yes** | no | reads array + proto | src map, IC slot |
| `set_elem ra, ri, rv` | array, index, val | — | may grow, transition element kind, setter | any | **yes** | **yes** | no | writes array | src map, IC slot |
| `array_length rd, ra` | array | Number (zero-extended, never negative) | none | none | no | no | no | reads | src map |

### 1.6 Functions / calls

| Opcode | Operands | Result | Effects | Exceptions | Alloc | Reentrancy | Suspension | Memory | Debugger |
|--------|----------|--------|---------|------------|-------|------------|------------|--------|----------|
| `closure rd, fid, env` | function id, env | closure object | none | none | **yes** | no | no | heap write | src map |
| `call rd, rf, args[]` | callee, args | any | **full user code** | any | yes | **yes** | **yes** (if callee async) | reads/writes arbitrary | src map, call IC slot |
| `call_method rd, ro, rk, args[]` | obj, key, args | any | as call + getter | any | yes | **yes** | **yes** | arbitrary | src map |
| `new rd, rf, args[]` | ctor, args | object | full user code (constructor) | any | yes | **yes** | no | arbitrary | src map |
| `get_this rd` / `get_super rd, rk` / `get_arguments rd` | — | value | none | none | no | no | no | reads frame | src map |

### 1.7 Control flow

| Opcode | Operands | Result | Effects | Exceptions | Alloc | Reentrancy | Suspension | Memory | Debugger |
|--------|----------|--------|---------|------------|-------|------------|------------|--------|----------|
| `jmp L` / `jcc rcond, L` / `switch` | label(s) | — | none | none | no | no | no | none | src map |
| `ret rv` | value | abrupt return completion | none | none | no | no | no | none | src map |
| `loop_poll L` | back-edge target | — | none | none | **safepoint marker** | no | no | none | loop OSR point |

### 1.8 Exceptions

| Opcode | Operands | Result | Effects | Exceptions | Alloc | Reentrancy | Suspension | Memory | Debugger |
|--------|----------|--------|---------|------------|-------|------------|------------|--------|----------|
| `throw rv` | value | abrupt throw | none | propagates | no | no | no | none | src map |
| `catch rd` (handler entry) | — | pending exception | clears pending state | none | no | no | no | frame write | handler map |
| `finally_enter` / `finally_end` | — | — | runs finally block | may rethrow | yes | **yes** | no | frame | handler map |
| `iterator_close` | iterator, completion | — | calls `return()` | any | yes | **yes** | no | arbitrary | src map |

### 1.9 Modules

| Opcode | Operands | Result | Effects | Exceptions | Alloc | Reentrancy | Suspension | Memory | Debugger |
|--------|----------|--------|---------|------------|-------|------------|------------|--------|----------|
| `import rd, spec` | module specifier | namespace/binding | linking may evaluate modules | any | yes | **yes** | **yes** (TLA) | module records | src map |
| `export ...` / `link_module` / `eval_module` | — | — | module evaluation | any | yes | **yes** | **yes** | module state | src map |

### 1.10 Async / generators

| Opcode | Operands | Result | Effects | Exceptions | Alloc | Reentrancy | Suspension | Memory | Debugger |
|--------|----------|--------|---------|------------|-------|------------|------------|--------|----------|
| `await rd, rp` | promise | resumed value | enqueues reaction | any | yes | **yes** | **yes — suspends** | promise state | src map |
| `promise_reaction ...` / `microtask_enqueue/dequeue` | — | — | runs jobs | any | yes | **yes** | no | job queue | — |
| `yield rd, rv` / `gen_resume rd, mode, rv` | value, mode | yielded/resumed | suspends generator | any (throw-in) | yes | **yes** | **yes — suspends** | generator state | src map |

### 1.11 Buffers / typed arrays

| Opcode | Operands | Result | Effects | Exceptions | Alloc | Reentrancy | Suspension | Memory | Debugger |
|--------|----------|--------|---------|------------|-------|------------|------------|--------|----------|
| `ta_get rd, rta, ri` | view, index | Number/BigInt | none if in bounds | RangeError (OOB), TypeError (detached) | no | no | no | **typed backing read** | src map |
| `ta_set rta, ri, rv` | view, index, val | — | none if in bounds | RangeError, TypeError | no | no | no | **typed backing write** | src map |
| `new_buffer rd, len, kind` | len, kind (fixed/resizable/shared/growable) | buffer | none | RangeError | **yes** | no | no | external backing | src map |
| `atomics_op ...` | SAB view, index, ... | value | shared-memory ordering semantics | RangeError, TypeError | no | **yes** (shared) | no | **shared memory, explicit ordering** | src map |

### 1.12 Generic operations

| Opcode | Contract |
|--------|----------|
| `helper_call rd, HID, args[]` | full canonical semantic helper call for any unsupported/special case (FINAL.md §3.2 "Generic operations"). Always available; never optimized away. |

## 2. Structural verifier contract (Phase 1.2)

`src/vm/verify.rs` must check, before any execution:
1. well-formed CFG (all branch targets are block starts; no fallthrough into nowhere);
2. register usage (defs dominate uses; no use of undefined register);
3. stack balance (operand stack depth consistent at every join point);
4. exception-handler metadata covers every throwing opcode region;
5. call/allocation/safepoint markers present where required;
6. versioned encoding accepted.

## 3. Generic test mapping (gate requirement)

Every opcode family above maps to a generic test suite (AGENTS.md §5.2):
`tests/vm/conformance/` per family + `tests/vm/differential/` vs node v22.23.3 (V8 12.4).
Current behavioral coverage to preserve: 734 lib tests, 1200+ integration tests
(reports.md §13) — coverage is behavioral, not test count.
