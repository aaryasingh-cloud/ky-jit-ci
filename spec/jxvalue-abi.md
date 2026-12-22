# JXValue Boundary ABI — Draft

- **Status**: Phase 0 draft (FINAL.md §4.2, §18 P0). **Not frozen** — FINAL.md §0.2 forbids
  freezing NaN-boxing / pointer compression / representation before measurement.
- **Rule**: semantic value types are separate from physical representation. At dynamic
  boundaries (bytecode registers, heap slots, ABI crossings, observable stores) use the
  tagged `JXValue`. Inside verified PC-SSA regions, keep primitives/references unboxed
  when proven. Box only at actual dynamic boundaries (FINAL.md §4.2).

## 1. Semantic value types (FINAL.md §5.4)

Undefined, Null, Boolean, Number, BigInt, String, Symbol, ordinary objects, arrays,
functions, proxies, typed arrays, buffers, plus dynamic top type (`JxValue`).

## 2. Current representation (baseline to migrate)

From the existing code (`src/ir/shapes.rs`, `src/ir/types.rs`):

- Every heap field slot is one **8-byte tagged slot** (`FIELD_SLOT_SIZE = 8`); a field's
  `Type` decides how the slot is *interpreted*, never where it lives.
- `Type::JxValue` is the top of the object sub-lattice; integer-by-default tagged slot.
- Type lattice already includes `I32{range}`, `U32{range}`, `I64{range}`, `F64`,
  `OrderedF64`, `NonNaNNonNegZeroF64`, `Bool`, `Null`, `Undefined`, `JxValue`,
  `ShapeObject(u16)`, `ShapeUnion(≤4)`, `GenericObject`, `ArrayObject(ElemKind)`,
  `MapObject/SetObject/WeakMapObject`, `Latin1String`, `UTF16String`, closures/functions.

## 3. Boundary ABI draft (JXValue, 64-bit tagged)

```
 63        48 47      32 31            0
+-----------+----------+---------------+
|  payload  |  tag     |   ...         |   <- DRAFT layout, not frozen
+-----------+----------+---------------+
```

Draft tag classes (to be validated against object density, decode cost, allocation rate,
GC cost, pointer security, cache behavior, ABI impact on x86-64 and AArch64 — FINAL.md §4.2):

| Tag class | Contents |
|-----------|----------|
| Int32 | small integers inline (tagged) |
| Heap pointer | String / Object / Array / Function / Closure / Symbol / BigInt |
| Special | Undefined, Null, Boolean, (hole) |
| Double | either inline NaN-boxed or heap-boxed Number — **decision deferred** |

Candidates under evaluation (FINAL.md §4.2): conventional tagged 64-bit; NaN-boxing
where target+GC constraints allow; compressed references where heap limits make them
beneficial.

## 4. ABI rules

1. One JXValue representation shared by JX-VM and JX-Metal — no private native
   representation the bytecode runtime cannot interpret (FINAL.md §4.1).
2. Native fast paths may use unboxed values and proven offsets **internally**, but
   boundary values, heap references, object identity and GC participation obey this ABI.
3. Representation narrowing is legal only when exact JS conversion, overflow, signed-zero,
   NaN, identity and exception semantics are preserved (FINAL.md §5.4). BigInt never lowers
   to wrapping machine integers. Bitwise implements ToInt32/ToUint32 + shift rules.
4. GC participation: every JXValue slot in a heap object is walked via the shape's
   `FieldDesc::is_reference`; raw pointers into movable heap cannot survive a moving
   safepoint unless pinned/relocatable (FINAL.md §12.2).
5. Version: `JXVALUE_ABI_VERSION = 1 (draft)` — carried in every native artifact manifest.
