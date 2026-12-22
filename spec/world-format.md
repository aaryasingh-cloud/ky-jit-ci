# Compilation World & Host Summary Format

- **Status**: Phase 0 contract (FINAL.md §2.2, §2.3, §11; §18 P0)
- **Rule**: every compilation unit declares its world. Invalidation is dependency- and
  effect-based — no global epoch (invariant 6).

## 1. World declarations (FINAL.md §2.2)

| World | Definition | Specialization rule |
|-------|-----------|---------------------|
| **Closed** | Complete source/module graph + all imported function summaries known; host/runtime intrinsic identities and effect summaries versioned; dynamic module additions and unmodeled codegen excluded or routed to generic | Whole-program specialization allowed under dependency manifest |
| **Bounded-open** | Defined set of imports/extension points/host functions may vary; unknown entities get conservative summaries | Guards + dependency manifests protect every fact relying on a bounded assumption |
| **Open** | Dynamic code, external mutation, unknown calls possible | Local guarded specialization only; whole-program stability never claimed without enforceable contract |

Current engine is effectively **closed-world** (reports.md header: "closed-world JavaScript
subset"; `CLOSED_WORLD_FORBIDDEN` gate in `src/frontend/parser.rs`). Direct eval,
`new Function`, reflection, proxies and unknown host callbacks must not trigger a universal
global epoch — they invalidate only the lexical/code/object/host/reachable-world
dependencies their semantics can affect; where the precise dependency is unknown, the
affected operation stays generic (FINAL.md §2.2).

## 2. FunctionSummary format (FINAL.md §2.3)

```rust
FunctionSummary {
    semantic_signature,
    accepted_parameter_facts,
    result_facts,
    reads,
    writes,
    may_throw,
    may_call_user_code,
    may_call_host,
    may_reenter,
    may_allocate,
    may_capture_parameters,
    may_suspend,
    may_access_shared_memory,
    atomic_ordering,
    allocation_and_escape_behavior,
    continuation_requirements,
    body_hash,
    transitive_dependency_hashes,
    host_world_policy,
}
```

- Generated from verified PC-SSA; composable only under a matching semantic/world policy.
- Registered runtime/host summaries are **trusted computing base**, versioned (FINAL.md §16).
- Unknown calls receive conservative summaries.

## 3. Effects model (FINAL.md §6.5)

```rust
Effects {
    reads, writes,
    may_call_user_code, may_call_host, may_reenter,
    may_throw, may_allocate, may_safepoint, may_suspend,
    may_access_shared_memory, atomic_ordering,
}
```

Ordinary memory dependence does not encode shared-memory ordering; SharedArrayBuffer and
Atomics use explicit ordering semantics and are excluded from ordinary private-heap
transformations unless their memory model is proved. Current engine already has
`src/ir/effects.rs` (`EffectAnalyzer`, `LocationSet`) — evolve, don't replace.

## 4. Continuation state format (FINAL.md §13)

```rust
Continuation {
    function_id, bytecode_version, bytecode_pc, resume_phase,
    live_registers, live_references, lexical_environments,
    pending_call_state, pending_reference_state,
    exception_stack, finally_stack, iterator_and_close_state,
    constructor_and_this_state, async_or_generator_state,
    virtual_objects_and_identity, realm_and_host_state, debugger_state,
    leases_to_release_or_preserve,
}
```

Every native→generic edge reconstructs the exact language-level state and effect phase
(invariant 7). Current starting point: trap-based resumer in `src/tiers/dispatch.rs`.

## 5. Artifact world manifest (FINAL.md §11)

Every native artifact carries: artifact format version; JX compiler identity; PC-SSA/fact
verifier version; bytecode/source/module identity; **complete transitive dependency
manifest**; target triple + CPU/OS features; calling-convention/runtime ABI version;
object/shape layout ABI version; GC/safepoint/stack-map ABI; exception/unwind/continuation
ABI; semantic + FP profile; host/intrinsic summary identities; relocations; source/bytecode
mappings; proof provenance remarks. A cache hit is valid only if the **complete** world
manifest matches — source hash + CPU type is insufficient.
