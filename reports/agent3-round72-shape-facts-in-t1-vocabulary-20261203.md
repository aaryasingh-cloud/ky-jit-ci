# Round 72 — shape facts in the T1 / FactRef vocabulary

Date: 2026-12-03
Owner: agent 3 (Metal / native path)
Files touched: `src/opt/t1_numeric.rs`, `src/ir/summary/dps.rs`,
`tests/verify/dps_facts.rs` (owned), plus the mechanical exhaustive-match and
mirror updates the compiler demanded in `src/opt/t1_pass.rs`,
`src/opt/t1_mem.rs`, `src/verify/dps.rs`, `src/bin/jx/llvm_entry.rs`,
`tests/llvm_smoke.rs`, `tests/cranelift_pipeline.rs`.

## 1. What was asked

Round 70 left the follow-up blocked: `T1Fact` and `FactRef` were closed enums
matched exhaustively, so a shape fact could not be projected into the T1
witness vocabulary and the fact-driven side channel could not cite one. Open
both **additively**, carrying the realm-stable `ShapeContentHash` (never the
process-local `ShapeId` — F6), project the three shape families through it,
update every exhaustive match site, and measure the admission delta.

## 2. Vocabulary additions

### 2.1 `T1Fact` (src/opt/t1_numeric.rs)

```rust
ShapeFact(ValueId, ShapeContentHash),
PrototypeFact(ValueId, ShapeContentHash),
OwnDataProperty(ValueId, T1PropertyKey, ShapeContentHash),
```

plus `T1PropertyKey { Static(u32), Dynamic }` — the plain-data mirror of
`ir::pcssa::effects::PropertyKey`. `PropertyKey` derives no `Ord`, so it
cannot sit inside the ordered `T1Fact` key; the mirror is a bijection over it
and is what the serialized `FactRef` carries.

`fact_kind` maps all three to `FactKind::ShapeProperty` (the family
`ExactType`/`TypedArrayKind` already belong to), and `fact_killed_by` puts
them on the value-subject arm — so an unknown call kills them exactly as it
kills every other shape-state proof.

### 2.2 `FactRef` (src/ir/summary/dps.rs)

```rust
ShapeFact(u32, [u8; 32]),
PrototypeFact(u32, [u8; 32]),
OwnDataProperty(u32, T1PropertyKey, [u8; 32]),
```

The digest travels as 32 raw bytes. `to_t1_fact` refuses the reserved
all-zero digest (`ShapeContentHash::ZERO` is the explicit "no identity"
marker, not a digest), so a plan carrying one round-trips to nothing rather
than to a forged identity.

## 3. Projection design

`project_to_t1` now takes the `RealmStableIdentities` the same producer run
published, and resolves each shape family through `shape_family_identity`:

* `ShapeFact` / `PrototypeFact` — `RealmStableIdentities::for_fact`, which
  matches the exact `(value, local shape id)` pair, so an identity recorded
  for a *different* shape of the same value is not this fact's identity.
* `OwnDataProperty` — names no shape, so its identity is the one published
  beside the `ShapeFact` for the same value ("this value has this own data
  property" is a claim about that value's shape).
* anything else, or a zero digest — `None`. Fail closed.

`DpsFactFunctionInput` therefore gained an `identities` field: the two halves
are one claim and travel together, and without the table a shape family
cannot be projected at all — which is the conservative direction.

Both the planner and `verify_dps_facts` project through the *same* identities
from the *same* input, so the `t1_added` delta the checker re-derives is the
delta the planner recorded.

**A shape fact is a proof input only.** No T1 transform is licensed by one,
so projecting it can only widen the evidence a plan records — never turn a
helper call into a direct lowering (F3).

## 4. Adversarial evidence (tests/verify/dps_facts.rs, 7 new tests)

| Test | What it pins |
|------|--------------|
| `a_shape_fact_projects_through_its_realm_stable_content_hash` | producer fact → `FactRef` → `T1Fact` recovers exactly the published digest; the honest plan verifies |
| `a_shape_fact_without_a_published_identity_is_not_projected` | facts still establish, nothing projects — no zero digest standing in |
| `the_projection_is_a_function_of_content_not_of_the_local_shape_id` | **F6**: same content under two local ids → identical plan; same local id under different content → different plan |
| `a_forged_shape_digest_is_rejected` | a recomputed-hash plan citing an unpublished digest → `T1DeltaMismatch` |
| `a_plan_that_invents_a_shape_citation_is_rejected` | a plan recording a shape fact the producer never emitted → `WitnessRejected` |
| `a_shape_fact_is_a_proof_input_only` | shape facts alone license no direct op; adding them to an already-direct plan moves no decision |
| `a_shape_citation_survives_the_artifact_round_trip` | bincode `to_bytes`/`from_bytes` returns the same digest and still verifies |
| `the_side_channel_now_carries_corpus_shape_evidence` | the measured delta (below) |

## 5. Admission delta

Measured on the corpus-shaped property image (allocation + static-key load +
static-key store — the shape every corpus object access lowers to):

```
corpus property shape: direct sites 2 (unchanged), shape citations recorded 3
of 4 established facts
```

**No corpus shape is newly admitted.** The property sites were already direct
at the *grammar* level (`missing_property_guards` reads `Fact::ShapeFact` /
`OwnDataProperty` / `PrototypeFact` directly); what changed is that the side
plan now *records* the shape evidence in `t1_added` and the main plan's basis
carries it. Two structural reasons no new admission appears:

1. the Metal scalar bridge declares no T2 property site and no T3 call site
   to the planner (`fact_functions_for`), so the side plan's site list is
   empty and `conform_to_plan` refuses any `Direct` site the planner records;
2. no admitted T1 transform requires a shape fact, so a shape citation can
   never move a `Direct`/`HelperCall` decision.

The vocabulary, the projection and the artifact format are now in place; the
wiring that would let a *declared* property site stand on a shape citation is
a follow-up for whoever declares those sites.

## 6. Verification

| Check | Result |
|-------|--------|
| `cargo build --bin jx` | clean (1 pre-existing dead-code warning, `build_fact_index`, test-only) |
| `cargo test --test verify` | **332 passed / 0 failed** (was 325) |
| `cargo test --lib opt` | 200 passed / 0 failed |
| `cargo test --lib ir` | 419 passed / 0 failed |
| `cargo test --lib -- opt:: ir:: verify:: summary ic:: pcssa` | 846 passed / 0 failed |
| `cargo test --bin jx` | 74 passed, 1 pre-existing failure (`eshost_error_tests::final_jx_error_chain_matches_eshost_regex`, documented since Round 65, in forbidden `src/bin/jx.rs`) |
| `cargo test --features llvm-backend --test metal_bench` | 31 passed / 0 failed / 1 ignored |
| `llvm_smoke`, `llvm_exec`, `llvm_f64loop`, `llvm_multiblock`, `llvm_callback`, `llvm_exceptions`, `cranelift_pipeline`, `cranelift_artifact`, `metal_gates`, `metal_v2_live`, `metal_m3`, `metal_multifn`, `metal_objects`, `metal_harness`, `metal_adversarial`, `metal_artifact`, `ic_guard_recipes` | all green |
| kernels vs node | fib=832040, mandelbrot=97350000, spectral=0, fannkuch=-29539, nbody=-5902 — **all exact** |
| `reports/t262_verify/regress_gate.py` | PASS=1092 FAIL=8 (99.27%), **0 newly-failing**, 3 newly-passing, **0 kernel mismatches**, VERDICT: OK |

Pre-existing reds left alone (other agents' WIP): `cargo test --lib` has 43
failures in `backend::x86_64` (15), `e2e` (16), `frontend` (9), `tiers` (1),
`vm` (2) — all "Illegal return statement"-class frontend/backend work, none
in `opt`/`ir`/`verify`/`summary`; and `tests/vm_gc_stats.rs` does not compile
(`runtime::value::GcCounters`/`GcFootprint`/`RetainedCapacity` absent).

## 7. Note for the record

`PlanFact.fact` (the side plan's `established` list) still serializes the
grammar payload, which carries the process-local `ShapeId`. That is the
documented design — the grammar payload keeps the local id the in-process
consumers need, and `verify_dps_facts`'s established-set comparison is
load-bearing on it — and it predates this round. The **new** variants carry
only the 32-byte digest, which is what the F6 constraint covers here.