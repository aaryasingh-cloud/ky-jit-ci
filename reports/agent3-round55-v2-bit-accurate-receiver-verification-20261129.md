# Agent 3 — Round 55 freshly verified V2 VM checkpoint

Timestamp (UTC): 2026-11-29T11:05:42.924623+00:00

## Pinned snapshot and executable integrity

- Frozen source manifest SHA-256: `78c100d440f0bade2bee0b0f0dca32d80924b01889b0e4441ef31a46dd507656`
- Frozen `src/vm/native_transfer.rs` SHA-256: `7a5fd3fce959f2e18f2d93d79ec7905aca04d3069e04a086709633f3a3339a4b`
- Pinned Rust library test executable SHA-256: `025695ebe01058779e75bc6fb0934ac7e4e6e00aed47397fecb82e3784c442d4`
- Pinned VM CLI SHA-256: `87d22ca8bd66278ca9436090940a89a1345f503e2609010225d930f332efa6c0`
- All 950 source-manifest checks passed before/after Rust tests and before/after CLI build. No source drift within frozen snapshot.

## Fresh results against that exact snapshot

- 120/120 unique targeted Rust unit tests PASS, zero failures, including 29/29 receiver/V2, 18/18 continuation, 5/5 callback, 26/26 MSSA continuation/frame, 7/7 VM ordinary physical ownership, 6/6 Agent1 native physical context, 9/9 canonical collection, 10/10 RuntimeContext and 10/10 exception unwinding. Four new V2 tests cover NaN payload, sign-of-zero, phase and DWARF FPR/GPR.
- Strict VM-only Test262 frozen: **1,314/1,314 PASS**, exactly 1,312 pass→pass and 2 fail→pass compared to original frozen baseline; 8 strict-tier witness controls pass, zero AST/interpretive fallback.
- Independent relational VM Test262: **364/364 PASS**, no losses.
- Original 1,295-case cohort: **774 pass, 10 fail, 511 unverified**, transition counts unchanged exactly: 774 pass→pass, 10 fail→fail, 511 unverified→unverified.
- Compiled native numeric kernels: **5/5 expected checksums** with `JX-TIER: compiled` and **5/5 Node.js output agreements** (fib, mandelbrot, spectral, fannkuch, nbody). These are compiled kernels, **not** native-to-VM V2 exits; wall times under concurrent agent compiler load are diagnostic only.

## Material constraints and coordination

- Existing receiver and root/GC algorithms preserved; no additional heap or interpreter created.
- Real V2 compiled transfers across native→VM: **0 certified**. A–F six scenarios not certified. Legacy `src/backend/llvm/gc.rs::JxTransferRecord` remains a 56-byte C4 record. The post-allocation V2 machine/stack/GC root producer and `jx_deopt_transfer_v2` runtime linkage are missing. No host effects replayed on rejected native transfers.
- V2 conservatively rejects object-bearing, multi-frame, non-primary realm, hidden finally/guest/iterator/async/generator state with no machine provenance. Do not weaken to fake native success. Exact missing producer and ownership fields are documented in `reports/agent3-round55-v2-physical-producer-contract-20261129.md`.
- Agent1 VM ordinary physical ownership only, legacy other object families; `CanonicalRoot` semantic receipt is not physical `GcHandle`. VM compaction rebuilds GcHeap requiring canonical→fresh physical alias rebind.
- Initial pinned realm integration (old snapshot) showed **8/9 pass, 1 failure**: `r2.Array(1,2,3) instanceof Array` incorrectly true across distinct home realms, despite prototype identity being correct. Agent 2 independently repaired the Array-specific brand-only `instanceof` branch in live `src/vm/ops_classes.rs`. Replayed all **9/9 realm tests PASS** on a separate source snapshot with exactly that one updated file. Overlay SHA256 `812d719c77188600dadbb55b1f46c785a3801093736f112706545fade40f1f52`; overlay pinned realm-test executable SHA256 `6cad7e68e91b92e2527665ff51ac70ccf630081c7dd61f1372b546ce28a149a7`. This independent overlay result is not attributed to the older strict Test262 CLI source. **Fresh LLVM-enabled Metal metadata: 21/21 PASS** (separate pinned test executable SHA256 `9868b0e0625b257bfa8ebe88f076322ae288a2f6f98bd6fc276bdc994a339139`). These inspect state maps/ELF transfer imports, **not real runtime-produced V2**.
- Test results are from pinned snapshot, not a promise that newer concurrently modified live files will match.

Evidence: `/mnt/sharedata/worktrack/agent3-round55-20261129/ieee-transfer/round55-verified-evidence.json`.

## Final Round 55 verification totals

- **141/141 fresh Rust tests passed** within the original frozen source: 120 receiver/GC/continuation/exception/metadata Rust unit tests and 21 LLVM Metal metadata integration tests.
- **9/9 realm tests passed** in an independently pinned overlay incorporating Agent2’s separate one-file cross-realm Array instanceof correction; one-file overlay is a different source snapshot and is not mixed into the original 141 count.
- **1,314/1,314 strict VM Test262**, **364/364 relational**, **1,295 cohort unchanged** and **5/5 compiled checksum kernels** from pinned original CLI SHA256 `87d22ca8bd66278ca9436090940a89a1345f503e2609010225d930f332efa6c0`.
- **0 certified live compiled Metal→VM V2 transfers**. The 21 LLVM tests certify metadata and emitted transfer stubs, not A–F runtime cross-tier execution.
- Evidence SHA256 `f6281ef4c34041b78989c038971da359d398b8936e8225989e17c2af81ba8eac`, under `/mnt/sharedata/worktrack/agent3-round55-20261129/ieee-transfer/`.
