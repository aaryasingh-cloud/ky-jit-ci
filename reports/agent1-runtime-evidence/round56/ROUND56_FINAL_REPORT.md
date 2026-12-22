# Agent 1 Round 56 — physical heap correctness, recovery and profiling
**Status: GC_LEAK_REPAIRED__CHECKED_ALIAS_AND_CANONICAL_ROOT_BRIDGE_VERIFIED__STRICT_RECONCILED_VM_GREEN__INDEPENDENT_DYNAMIC_NATIVE_TRACING_AND_METAL_BLOCKED**
**Full runtime unification / production handoff: FALSE.**

## Production patch and safety
Only Agent1-owned source `src/gc/generational.rs` and `src/runtime/value.rs` changed:
- GcHeap::Drop stops/joins the background marker before freeing its three original backing spaces, using exact allocation sizes and alignment. Native semispace swapping does not change allocation ownership. Existing semantic Heap::Drop destroys Rust dynamic field buffers before nested native owner destruction.
- GcHeap::alias_handle validates existing heap ID/slot/generation and uses existing root registration/insertion barrier, avoiding raw allocation-start walks. No weakening of raw-pointer pin validation. VM physical alias pins use the checked path.
- Heap::pin_migrated_root and Heap::pin_canonical_from_physical_root give a rooted semantic receipt for the same native-owned ordinary object; stale/foreign handles and unrelated native objects reject. An independently held raw GcHandle alone still does not guarantee semantic graph retention. Rebind after semantic compaction, do not bitcast.
- New graph tests exercise nested dynamic properties, prototypes, legacy references, bound receiver cycle, actual native relocation and VM semantic compaction. Direct optimized and ASan tests additionally force native GC during a simulated Rust callback that mutates then exits abruptly. Native tracing of dynamic Vec<Value> remains semantic-root-projected/conservatively pinned, not independently implemented in GcHeap. No native compiled JS object claim.
- The full FINAL(2).md is not present at the inspected server repository paths; used operative FINAL.md architecture extract, BASELINE, AGENTS, WORKTRACK, R54/R55 evidence and owner contracts.

Source hashes:
{
  "src/gc/generational.rs": "e67741b51b5d2054c3af28fd059ca30936a2de318734aaffb8e59703bf8cf925",
  "src/runtime/value.rs": "d28d250a97d1f016c6a74d119171c19d08ed4af2e624bba3166cbc16e341b5db"
}
945-input v2 snapshot, zero frozen drift; live drift after freeze: ['src/backend/mssa.rs', 'src/opt/escape.rs']. Source manifest SHA e2fa3a406668606ff302d64ac752e94dde3000554c76d219db3731addfb03eb8. Patch SHA a23ee95eaafc044f51d232a3147f332d499fec4d25dfd3a135e7915f9dd954fc.

## Exact regression evidence
- **261/261** pinned v2 Rust tests (257/257 prior, 4/4 new, no missing). SHA e96e53eb2367f585318b24dacbe8eb314cc70d94bff1ec2f34517b93bc989948.
- Agent3 native root bridge **6/6**, native transfer receiver **29/29**, broader VM **405 PASS / 3 FAIL**; three named failures were already recorded in R54/R55. Prior R55 one new Error.prototype failure recovered.
- Agent2 clean reconciled production CLI SHA **9f8116fefc4b73627f73352b7f86fb00f3c6873c2d5fd423dfbd2214331e78ce** includes exact Agent1 changed source hashes. **1,314/1,314**, relational **364/364**, realm-aware RegExp **274/274**, zero failures/unverified, explicit VM-only witnesses. No AST compile shim in this build. Its source differs from Agent1 v2 in three Agent3 VM files: ['src/vm/helpers.rs', 'src/vm/interpreter.rs', 'src/vm/native_root_bridge.rs']; don't pretend those pins are the identical revision.
- Independent exact same-source representative replay across Temporal.Instant, Temporal.Now, RegExp: Round55 **0/12**, reconciled Round56 **12/12**. Source/header hashes identical. This supports semantic source-version drift and Agent2 Error constructor/toString repairs, not a reversal of native ownership; do not attribute every individual scenario to one patch.
- Round51 native **31/31 optimized, 31/31 ASan**, both **128-seed** stress campaigns fresh PASS. All with exact v1 physical-source snapshot; Agent1 files unchanged in v2. ASan leak detection enabled. Fresh alias/drop and semantic graph/500k ASan probes also exit 0.
- The first unit build snapshot failed on Agent3 test borrow error E0499. Agent3 fixed live source; v2 freeze compiled without editing other agents' files. Initial exact-test script omitted 20 should-panic names because a display suffix was mistaken for a test-name component; corrected runner executed all 261.

## Measured performance
Matched Rust -O direct native backing lifecycle, 32 rounds: 62,592 -> 4,096 KB peak RSS (93.5% lower). Existing checked alias 4,000 iterations: 794.39 -> 0.061 ms in deliberately worst-case raw old-object registration workload (not whole-VM speedup).
Direct semantic heap 500k allocations: {'before': {'ms': 625.8140000000001, 'rss_kb': 60666.0}, 'after': {'ms': 613.9815, 'rss_kb': 35352.0}} (four alternating optimized trials, same checksum, four semantic compactions).
Original strict VM JS allocation test: {'round54': {'wall_sec': 3.44, 'rss_kb': 41308}, 'round55': {'wall_sec': 3.67, 'rss_kb': 82720}, 'round56_reconciled': {'wall_sec': 3.72, 'rss_kb': 56668}} (three rotated cold dev-opt1 trials, shared VPS; exact original input). RSS R55 -> reconciled R56 31.5% lower, speed not recovered. No release-profile parity claim.
Type size profiling: header 24, HeapObject 40, PhysicalObjectSlot 40, GcHandle token 24 embedded in slot, GcHandleSlot 16, Value 32, CanonicalRootSlot 24 bytes. Approximate lower bound per ordinary one-field allocation: 64 physical bytes + 40 semantic slot + 16 native handle table + 32 field slot = 152 bytes, not including vector capacity/allocation overhead or descriptor metadata. End workload 41,253 objects, field capacity 1,320,096 bytes, native used 2,640,192 bytes, physical roots 41,253. Native bytes_allocated metric remains zero despite allocations; don't use it for lifetime allocation accounting. Direct root registration insertion/removal checked; initial allocation fast path still uses recent-allocation cache.
Private VM-only minor allocation threshold=0 experiment: {'control': {'ms': 597.544, 'rss_kb': 34342.0}, 'candidate': {'ms': 473.929, 'rss_kb': 36256.0}}. NOT deployed: more than 20% direct allocation time improvement with ~5.6% higher RSS; requires long-live/full VM, pause and reference-tracing gates.

## Remaining dependencies
- Native independent dynamic JS Value tracing/barrier design still blocked on index-to-handle/traceable representation and complete VM/Metal safepoint graph ownership. Conservative physical strong handles and semantic graph tracer retained, so no unverified dead-root removal or duplicate payload.
- Ordinary Object only. Array, closure/env, typed-array/buffer, native internal-slot/exotics remain explicit legacy.
- Agent3 pre-entry root bridge accepted at Rust-unit level; compiled producer must provide real artifact attestation, post-regalloc physical machine locations, complete safepoints/derived refs, hidden roots, exact effect phase and realm; no replay. No actual Metal AllocObject/cross-tier compiled identity certified. Agent2 retains all property algorithms.
- Fresh newest v2 VM CLI build still queued (job ewvotj3w1q) behind shared Cargo lock as of report. No newer v2 CLI Test262 credit until its binary and manifest are pinned/replayed. Agent2 reconciled CLI strict gates are green as separately recorded. No other agent's source or process overwritten or terminated.
