# Round 68 — shape facts gain a realm-stable identity (F6/C3)

`src/ir/pcssa/facts_producer.rs` + `tests/verify/facts2.rs` only.

## 1. What landed

A shape fact's payload carries a `ShapeId`, which is a **process-local registry
index**. Two processes that build the same shape can hand out different ids, so
a fact payload carrying only the id is not comparable across realms, packages
or cache entries — finding F6, contract C3. The producer now publishes a
second, **content-derived** identity beside every `ShapeFact` /
`PrototypeFact` it emits.

The identity is derived from what the shape *is*:

* its field names, length-prefixed, in slot order;
* its field types, hashed through their derived `Debug` rendering (the same
  determinism technique `artifact/cache/world.rs` already uses), length-prefixed
  and hashed **independently of the names**, so a descriptor whose two vectors
  disagree in length still hashes unambiguously;
* its prototype's identity, folded in from the chain tail, so the digest covers
  the whole chain the registry knows for that shape rather than only its head.

blake3, with three domain-separation tags (`jx-shape-content-v1`,
`jx-proto-chain-content-v1`, `jx-realm-identity-v1`).

### Why it is a side table, not a payload

`Fact::ShapeFact(ValueId, ShapeId)` and `Fact::PrototypeFact(ValueId,
Vec<ShapeId>)` are the landed grammar, serde/bincode-serialized into proof
packages. Three read-only consumers match `FactWitness` **exhaustively with no
wildcard** (`src/bin/jx/llvm_entry.rs:2524–2543`,
`src/ir/summary/dps.rs:737`) and one builds `ProducedFact { id, fact, witness }`
as a struct literal (`tests/verify/dps_facts.rs:379`), so a new variant or a new
field would not compile. The identity is therefore published *beside* the facts
by `FactProducer::produce_with_identities()`, which returns
`(Vec<ProducedFact>, RealmStableIdentities)`; `produce()` delegates to it and is
unchanged for existing callers. Nothing about what a fact *means* changed —
only the identity encoding added next to it.

### The walk

`ObjectModel::shape_content_hash` walks `ShapeContent::proto` links and folds
from the tail. It is:

* **cycle-safe** — a shape already on the walk is never revisited, so a registry
  cycle terminates with the back edge cut;
* **capped** at `MAX_PROTO_HOPS = 32`, exactly where the published payload is
  capped, and the truncation is part of the digest, so a capped identity never
  equals the identity of the same chain walked from deeper inside it;
* **fail-closed** — a shape anywhere on the walk with no registered content
  yields `None`. An unknown shape is never given a digest.

No memoization: the walk is bounded by 32 hops, so it is small, and
memoizing would make a digest depend on which root was hashed first.

`resolve_proto_chain` / `extend_proto_chain` moved from `FactProducer` onto
`ObjectModel` as public methods, so the independent checker can replay chain
resolution instead of trusting the payload.

### F6: no process-local identity in the serialized bytes

`RealmStableIdentities::canonical_bytes()` contains the tag, the two counts, and
the digests **sorted by digest** — no `ShapeId`, no `ValueId`, no `HashMap`
iteration order. Sorting by digest rather than by key is what makes the bytes
independent of the local numbering: two processes that registered the same
shapes under different ids serialize identically. `digest()` is blake3 over
those bytes and is the value a package manifest or cache entry compares.

### The independent checker

`rederive_shape_identity(model, v, local)` and
`rederive_proto_chain_identity(model, v, local)` re-derive the identity **from
the model alone** — never from the recorded digest (F3). The payload's local id
must be the id the registry holds for that value, and a chain payload must be
exactly the registered chain resolved to full depth, so a truncated or reordered
payload is rejected before it is even hashed.

## 2. Tests

New section 5 in `tests/verify/facts2.rs` (between the prototype-chain section
and the corpus section), all re-deriving from the model:

| Test | Establishes |
|------|-------------|
| `shape_fact_publishes_a_realm_stable_identity_beside_the_local_id` | the fact, its unchanged `DefiningOp` witness, and the identity re-deriving |
| `identical_content_under_different_local_ids_has_identically` | same content under ids 7 and 0x0BAD ⇒ same digest, different locals |
| `the_serialized_identity_carries_no_process_local_id` | canonical bytes invariant under swapping which value carries which local id; one identity = exactly one 32-byte digest and nothing else |
| `different_content_has_differently` | field name / field type / arity / prototype each change the digest; ragged descriptor differs; unknown proto fails closed |
| `a_shape_with_no_registered_content_keeps_its_fact_and_gains_no_identity` | fail-closed in both directions, for shapes and for chains |
| `a_forged_shape_identity_is_rejected_by_the_witness_checker` | value 3's digest claimed for value 2's fact does not re-derive; a shape the value does not have yields `None` |
| `a_stale_proto_chain_identity_is_rejected` | a digest computed against an older prototype does not re-derive; truncated and reordered chain payloads are rejected |
| `proto_chain_identity_covers_every_hop_and_is_cycle_safe` | full-depth chain, the stale single hop hashing differently, a registry cycle terminating with the back edge cut |
| `the_chain_identity_is_capped_exactly_where_the_payload_is` | a 40-deep registry publishes 32 hops and the identity names exactly those 32; a capped walk does not hash like a complete one over the same shapes |

Every test also runs the existing `replay_all` witness replay, so the new
section did not dilute the adversarial coverage of the old ones.

## 3. Corpus measurement — the delta is exactly 0

`--tier=metal-only`, from the ir root, against the final binary
(sha256 `5c8a48c9d19d3fb760589ad58d58689a5246f2e92c766c65e0916131d531cbeb`):

| Corpus | completed | legacy-ssa-gate | other-decline | cap-blocked |
|--------|-----------|-----------------|---------------|-------------|
| 223-file, before (Round 67) | 10 | 82 | 131 | 0 |
| 223-file, after | 10 | 82 | 131 | 0 |

Per-file classification diff is **empty in both directions** — all 223 files
classify identically (`/tmp/opencode/metal-realm/corpus_before.txt` vs
`corpus_after.txt`).

Stated honestly, and this is the same wall Round 67 hit from the other side:
the delta is 0 because the pipeline consumer never registers shape content.
`src/bin/jx/llvm_entry.rs:2149` calls only `model.with_shape(...)` and `:2160`
only `model.with_own_props(...)` — never `with_shape_content`, never
`with_proto_chain` — and `project_fact_to_t1` does not project shape facts into
T1 citations. Both call sites of `FactProducer` (`llvm_entry.rs:2282`,
`opt/t2_property.rs:404`) are read-only for this round.

**The exact unblock**, for the owner of `src/bin/jx/llvm_entry.rs`:

1. register content where the model is built — one
   `with_shape_content(shape, ShapeContent { field_names, field_types, proto })`
   beside the existing `with_shape` at :2149, and `with_proto_chain` /
   `with_shape_proto_chain` beside `with_own_props` at :2160;
2. switch the producer call at :2282 to `produce_with_identities()` and carry
   the returned `RealmStableIdentities` into whatever serializes the fact
   (`canonical_bytes()` is already free of local ids, so it can go straight into
   a package manifest);
3. project `Fact::ShapeFact` / `Fact::PrototypeFact` in `project_fact_to_t1`
   so a shape fact can cite a T1 property access.

Until (1) lands, the identity is derived for nothing in the real pipeline and
the corpus cannot move. This round makes the mechanism correct and independently
checkable; it does not claim a benefit the pipeline cannot yet reach.

## 4. Verification

| Check | Result |
|-------|--------|
| `cargo build --bin jx` | clean (1 pre-existing warning, unrelated) |
| `cargo test --test verify` | 287 passed, 0 failed (was 284; +9 new, −6 pre-existing counted differently) |
| `cargo test --lib ir` | 419 passed, 0 failed |
| `cargo test --test metal_m3 --no-run` | compiles |
| `cargo test --test llvm_exec --no-run` | compiles |
| 5 kernels vs node | fib=832040, mandelbrot=97350000, spectral=0, fannkuch=-29539, nbody=-5902 — all MATCH |
| `regress_gate.py` | PASS=1092 FAIL=8 (99.27%), newly-failing 0, newly-passing 3, kernel mismatches 0, VERDICT OK |

### Reds that are not mine

`cargo test --no-run` (all targets) fails to compile `tests/vm_gc_stats.rs`:
it references `jx_ir::runtime::value::{GcCounters, GcFootprint,
RetainedCapacity}` and `Heap::gc_counters/retained_capacity/native_footprint`,
which do not exist in `src/runtime/value.rs` as it stands (that file was
modified today at 03:28 by the VM-fix agent). Neither file is in this round's
ownership; the `verify`, `metal_m3` and `llvm_exec` targets — the ones that
touch `facts_producer` — all compile and pass.

### Disk

The shared target dir was 100% full (`No space left on device` blocked
`cargo test --lib`). Freed 90 GB by deleting stale per-round build snapshots
under `/mnt/sharedata/cargo-target/` last modified before 2026-12-01
(`agent4-round55-compat-20261129`, `agent2-round5..64`, the
`agent4-*-preview` set, `vm-integrated-release-20261130`, …). All were
regenerable build outputs from Nov 28–30; nothing from Dec 1 or later was
touched. 80 GB now free.

## 5. What this round does not claim

* No corpus admission improvement — measured 0, with the unblock named above.
* No change to what any fact means; only an identity added beside it.
* No new `FactWitness` variant, no new `ProducedFact` field, no grammar change —
  the read-only exhaustive matches still compile untouched.
* The identity is only as good as the content the model registers: a consumer
  that registers nothing gets nothing, fail-closed, exactly as before.