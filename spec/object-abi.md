# Object / Value / Exception ABI — Draft

- **Status**: Phase 0 draft (FINAL.md §4.3, §12, §13; §18 P0)
- **Current-state sources**: `src/ir/shapes.rs`, `src/ssa/braun.rs` (Shape/ShapeId),
  `src/ic/full_ic.rs` (real shape guard word), `src/tiers/dispatch.rs` (resumer),
  `src/ir/guards.rs` (trap table / frame recipe), `src/gc/generational.rs`

## 1. Heap object layout (current, to be preserved at the ABI boundary)

```
+-------------------+----------------------+----------------------+
| object header     | field slot 0         | field slot 1 ...     |
| shape_id | flags  | 8-byte tagged JXValue| 8-byte tagged ...    |
+-------------------+----------------------+----------------------+
  offset 0            offset 8             offset 8 + i*8
```

- **Header**: guard word = `shape_id | flags<<16` (real object-header guard word used by
  ICs — `src/ic/full_ic.rs`). `ShapeId` is a `u16` index into the shape table.
- **Field slots**: `FIELD_SLOT_SIZE = 8`; `field_offset(i) = 8 + i*8`. Instance size is a
  pure function of field count (`align_up8(8 + 8*n_fields)`); the GC walks objects with
  exactly this rule (`FieldDesc`), so store and load always agree on slot location.
- **Shape descriptor** (`ShapeId → Shape`): field names, per-field `Type`, transitions.
  A shape describes layout/storage only — a shape match does **not** prove non-nullness,
  data-property status, prototype stability or absence of proxy behavior (FINAL.md §4.3).

## 2. Object model requirements (FINAL.md §4.3)

Ordinary objects; immutable shape/layout descriptors; shape transition structures; inline
and out-of-line property storage; property descriptors/attributes; prototype links +
precise local prototype dependencies (no process-wide mutation counter); dictionary-mode
objects; accessors/setters; proxy/exotic internal methods; functions/closures/lexical
environments; arrays with holes and element-kind transitions; Map/Set/Weak collections;
typed arrays and buffer views.

Arrays and buffers stay distinct categories (FINAL.md §4.4): ordinary Array, fixed
ArrayBuffer, resizable ArrayBuffer, fixed-length TA, length-tracking TA, SharedArrayBuffer,
growable shared buffer, DataView. A typed-array proof is never reused for an ordinary array.

## 3. Frame layout

### 3.1 Bytecode frames (JX-VM, new)
- Register file per frame + lexical environment chain + pending exception/finally/
  iterator-close state (Continuation model, `world-format.md` §4).
- Bytecode PC stored per frame for suspension/resume.

### 3.2 Native frames (current x86-64, to be generalized)
- `rbp`-based frames; INVARIANT: T1 always maintains `rbp` (reports.md §1.4).
- Trap table per function: `TrapEntry { id, kind, frame_recipe: Vec<u8>, resume_addr }`;
  `frame_recipe` = 3-byte records `{KIND_REG|KIND_STACK|KIND_CONST|KIND_MAP, a, b}`
  (`src/ir/guards.rs`, `src/tiers/dispatch.rs`).
- Resumer contract: entered with trap id in `rdi`, failing frame's `rbp` intact; stages
  sources below both frames, writes to canonical homes (GPR/XMM/slot), jumps to resume addr.

## 4. Exception model

- One exception model shared by both paths (invariant 2). Throw/catch/finally/iterator
  close/pending completion state are part of the continuation contract (FINAL.md §13).
- Every guard declares exactly where it fails and whether the operation has performed any
  observable effect: resume **after** the effect if performed, **before** it if not —
  never replay (FINAL.md §13).

## 5. GC contract at the ABI

- Precise generational collector; TLAB bump allocation; precise roots; explicit
  safepoints; slot-based old→young + SATB barriers (current: `src/gc/generational.rs`,
  nursery ~4.3µs, incremental <1ms).
- Native stack maps at every safepoint: live refs in registers/slots, derived pointers +
  relocation rules, pinned refs, virtual objects to materialize, continuation metadata
  (FINAL.md §12.2). Derived-pointer ban across moving safepoints (Readme §10.2).
- Safepoint poll sites: allocation slow path, every loop back edge, function entry
  (reports.md §4.3).

## 6. ABI versioning

`OBJECT_ABI_VERSION = 1 (draft)`; `EXCEPTION_ABI_VERSION = 1 (draft)`; both carried in the
artifact manifest (FINAL.md §11). Internal header layout may change before ABI freeze
(FINAL.md §0.2); the boundary contract above is what freezes at Phase 2 gate.
