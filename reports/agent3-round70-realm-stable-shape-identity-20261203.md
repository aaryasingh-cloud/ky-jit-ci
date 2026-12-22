# Round 70 — realm-stable shape identity beside the shape fact

Date: 2026-12-03
Owner: agent 3 (Metal / native path)
Files touched: `src/bin/jx/llvm_entry.rs` (production + 6 unit tests),
`tests/metal_bench.rs` (4 end-to-end tests). No other `src/` file.

## 1. What was asked

Publish a **realm-stable identity** for every shape fact the producer emits, so
a plan that cites a shape can be checked against the realm the artifact was
built for rather than against a process-local shape id. Finding F6 in
BASELINE.md is the reason: a transitive world match that encodes process-local
identities silently discards unrelated functions.

## 2. What landed

### 2.1 The identity is derived from content, not from an id

`ShapeInfo` (`src/lower/ast_to_ssa.rs:51-80`) has **no prototype field**, so the
registry does not know a shape's prototype. `ShapeContent::proto` is therefore
honestly `None` rather than a guess, and `shape_content_hash`
(`src/ir/pcssa/facts_producer.rs:497`) is fail-closed on unknown content — a
content hash over a `None` prototype is a hash over "prototype unknown", which
is exactly the claim being made.

### 2.2 The gate can only remove facts, never add them

The follow-up step as literally specified — projecting a shape fact into
`project_fact_to_t1` so a *plan* can cite it — is **blocked**, and the
substitute is deliberately weaker:

| Blocker | File | Detail |
|---------|------|--------|
| `T1Fact` has no shape variant | `src/opt/t1_numeric.rs:29-44` | `ExactType`/`TypedArrayKind` take `&'static str` over a closed interned vocabulary (only `"Float64Array"`) |
| `FactRef` has no shape variant | `src/ir/summary/dps.rs:113-125` | `to_t1_fact()` (`:147`) returns `None` for unknown kinds |

Both files are outside my ownership. What landed instead is an independent
fail-closed gate in `producer_facts`: `shape_fact_identity` (`llvm_entry.rs:211`)
plus `realm_stable_shape_identities` (`:~4370`) plus
`DpsWitness::shape_fact_is_realm_stable`. It can only *remove* a fact whose
identity does not match the realm the view was built for. It cannot invent one,
so it cannot turn a decline into an admission.

### 2.3 Registration sits beside the allocation

`with_shape_content` is registered beside `with_shape` at the `Op::AllocObject`
site: field names from `ShapeInfo::field_names`, field types from `field_tys`
with a `Type::JxValue` default, `proto: None`. `FactBasis` gained
`identities: RealmStableIdentities`, populated from
`FactProducer::new(&img, model).produce_with_identities()`.

## 3. Verification

| Check | Result |
|-------|--------|
| `cargo build --bin jx` | clean (1 pre-existing dead-code warning, `build_fact_index`, test-only) |
| `cargo test --features llvm-backend --test metal_bench` | 29 passed / 0 failed / 1 ignored |
| `cargo test --bin jx` | 66 passed, 1 pre-existing failure (`eshost_error_tests::final_jx_error_chain_matches_eshost_regex`, documented since Round 65, in forbidden `src/bin/jx.rs`) |
| `backend::llvm` / `backend::mssa` / `backend::metal_dispatch` | 90 / 80 / 40 passed |
| `metal_adversarial` / `metal_gates` / `metal_harness` / `metal_multifn` / `metal_c1` | 18 / 7 / 17 / 7 / 9 passed |
| `tests/verify` (dps_facts) | 324 passed |
| 5 kernels vs node v22.23.5 | fib=832040, mandelbrot=97350000, spectral=0, fannkuch=-29539, nbody=-5902 — all exact |
| `regress_gate.py` | PASS=1092 FAIL=8 (99.27%), newly-failing 0, kernel mismatches 0, VERDICT OK |
| 223-file corpus | 10 completed / 82 legacy-ssa-gate / 131 other-decline / 0 cap-blocked — **admission delta 0** |

## 4. Admission delta

**Zero.** Publishing an identity beside every shape fact changed no admission
in the 223-file corpus and none of the five kernels. That is the intended
result: the gate is a *removal* filter, and nothing in the corpus carried a
shape identity that failed the realm check.

## 5. Still blocked

Projecting shape facts into `project_fact_to_t1` so a plan can cite them. The
blocker is the closed `T1Fact`/`FactRef` vocabularies in
`src/opt/t1_numeric.rs` and `src/ir/summary/dps.rs`, both outside my ownership.
The fail-closed substitute is landed and is the honest state of the feature.