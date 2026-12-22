# Agent 1 — Round 47 runtime layout + GC stats

Scope: existing production `src/runtime/layout.rs` and `src/runtime/heap.rs` only. No changes made to VM/reference interpreter, production builds, other agents' patches, or baseline files.

## Fixed
- Reserve shape ID zero for arrays/strings; ordinary heap shapes start at 1.
- High-water shape bookkeeping for explicitly imported shapes prevents transition ID collisions.
- Refuse shape IDs larger than the GC header's 16-bit representation at allocation; fail safely rather than silently aliasing.
- Refuse impossible array, string and object layout sizes using checked arithmetic.
- The runtime heap's pause_stats now forwards the owning generational collector's actual pause record rather than a static zeroed record.

## Verification
- Actual in-tree layout module compiled via rustc --test with minimal sibling-type stubs: 8 passed, 0 failed, including zero-reservation, imported-ID and overflow tests.
- Full integrated Cargo tests requested in Termalin job pw03s70zpb (`runtime::layout`, then `runtime::heap`) using required shared CARGO_TARGET_DIR. The result is **not yet verified** because cargo is waiting on an active concurrent build's directory lock.
- See layout-direct-tests.log, layout-tests.log, heap-tests.log (when present), round47.patch, sha256-after.txt.

## Remaining constraints
- `Heap::value_to_ptr` still drops all reference/primitive values; proper canonical heap object conversion and precise tracing are separate work and are NOT resolved by this patch.
- Final Test262 and production GC/native safepoint verification remains required.
