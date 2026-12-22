# Agent 1 — Round 50: Native value/GC bridge work (in progress)

## Production edits, existing runtime only
- `src/gc/generational.rs`: introduced generation-checked, heap-identity-bound `GcHandle` roots with reused slots, validation against stale semispace object addresses, minor evacuation forwarding, major compaction remapping, and SATB insertion/removal barriers. Legacy GC root-list operations cannot invalidate handle slots.
- `src/runtime/heap.rs`: new explicit `NativeField::{Bits,Reference,NullReference}` initialization; each GC reference is validated before allocation and re-resolved after allocation-triggered nursery GC, using write barriers. Numeric/boolean scalar values are stored as real 64-bit bits, not discarded.
- Semantic `Value::Object` is an indexed arena ID, not a raw GC pointer. The older null-producing placeholder was removed: attempts to coerce arena IDs directly into native pointers now reject them explicitly instead of silently dropping references.
- Runtime-defined object shapes now install precise GC reference masks; the copying collector, promoted-object scan, concurrent major marker and compactor honor these masks. This prevents a scalar containing pointer-like bits from retaining or incorrectly relocating other objects.
- Compiled-module vs native-runtime shape metadata validated in both installation orders; masks are immutable. Module installs and new masks park the concurrent marker during hash-table mutation.
- Unsupported out-of-line native field storage rejects before allocation.

## Source-based verified evidence
- `native-direct-harness.rs` compiles the current source files themselves (IR dependency types are small stubs). `native-direct-results.log` passes 16 named checks, including handle generation/isolate isolation; nursery and old-gen compaction; relocation inside a native object allocation; 96-node chain; 160-node concurrent-marking/SATB chain; false-pointer scalar precision; preservation of raw scalar bits during old-gen compaction; ephemeron reachability; invalid-input validation.
- `repomix-agent1-gc-native.md`: 5-file source inventory produced by installed Repomix 1.19.0.
- `round50-native-handles.patch`: source delta from Round 50 pre-edit copies, not a replacement VM.
- `verification-manifest.json`: source and evidence SHA256.

## Not yet certified
- The full integrated `cargo test` suite has been queued on the shared Cargo build directory; `integrated-*.log` must report results before counting integrated passes. Active Agent 2/3 production builds use the same lock.
- Indexed semantic values and raw moving-GC object values still need a unified, specified tagged-value ABI and RuntimeContext guest-call integration. Explicit native typed fields are an intermediate checked bridge, **not** full ECMAScript compatibility.
- No fresh full Test262 replay, native optimized-path performance regression, whole-project zero-loss certification, or release AOT test is claimed by this round.
