# Agent 2 — Round 55 Final VM-Only Evidence (2026-11-29 UTC)

## Verification level
A fresh isolated VM-only JX executable and its production Rust library compiled successfully with Cargo build. The tested executable is /mnt/sharedata/cargo-target/agent2-round55/after-home-instanceof/jx; SHA-256 **415ee2ee737ea351f49b4bb88dab3741dbca4db09ba05cfaac7569a66a33fbcb**. The pinned libjx_ir.rlib SHA-256 is **50132d84e081e38c6c34b30457afc8f13f14b48c85146bfa9ef8a36717cbf1af**.

All 11 Agent2-owned files in the isolated VM build and shared production tree match byte-for-byte. The ONLY isolated overrides outside those source files are explicitly marked reference/AST threading shims for independently existing raw-pointer Send errors; strict VM-only test campaigns cannot execute these shims or any AST interpreter fallback. The live production build itself is NOT yet certified.

## Exact strict Test262 results

| Cohort | Pass | Fail | Unverified |
| --- | ---: | ---: | ---: |
| Frozen original Round54 1,314 | **1314** | **0** | **0** |
| Relational | **364** | 0 | 0 |
| Temporal.Instant | **18** | 0 | 0 |
| Padding | **52** | 0 | 0 |
| Trimming | **350** | 0 | 0 |
| Reflect.construct | **20** | 0 | 0 |
| RegExp all original sources, genuine JX native realm host | **274** | 0 | 0 |
| Original RegExp crossrealm sources x default/strict (subset above) | **18** | 0 | 0 |
| RegExp all sources, original unmodified legacy host JS stub | **256** | 0 | **18** |

The original nine crossrealm source files and harness have not been modified. Their Test262 default and strict-mode scenarios were actually executed in JX-VM, with 8 strict execution-tier controls and source/harness SHA verification; no synthetic RegExp prototype and no AST fallback. Those 18 passes are already contained in the 274 native-host passes and should NOT be added again.

The original unmodified legacy Test262 host still overlays createRealm with a throwing unsupported-host stub, hence its 18 UNVERIFIED outcomes. This is a host configuration distinction, not an engine pass attributed to missing evidence. All frozen 1,314 passed with zero losses (1296 previously pass plus 18 originally failing input scenarios, as tracked in frozen result transitions). Node/V8 differentials: 26/26 relational values/exception constructors/effect order; 2048/2048 UTF-16 pad probes.

All results, exact IDs, original file and harness hashes, tier witnesses and manifests are in /mnt/sharedata/cargo-target/agent2-round55/after-home-instanceof/ with subdirectories frozen1314, relational364, temporal18, pad52, trim350, reflect20, regexp274, regexp274-real-host and crossrealm18. The immutable combined summary is strict-combined-summary.json.

## Rust tests and bug repairs
**39/39 linked Rust integration tests passed**: 24 prior accepted Round54 tests, 12 newly added realm tests and 3 new shared semantic property tests. New tests cover independent heap-backed globals and intrinsic identities, real constructor home prototypes and crossrealm instanceof, native builtin function home realm, canonical error constructor and toString identity, foreign guest getter/setter receiver and observable effect ordering, moving-GC root preservation, realm global own descriptors, shared descriptor/property operations and correct observable ToPropertyKey String/Symbol/UTF16.

The first candidate regressed 2 String.trim variants because new real Error prototype inheritance made Object.prototype.toString shadow an old virtual Error.toString. Added an OWN canonical Error.prototype.toString native method and reverified trimming **350/350**.

Foreign arrays no longer pass instanceof the primary Array based solely on the realm-independent array brand; they observe actual prototype identity when multiple realms exist, while the original single-realm optimized path is preserved. Native functions likewise compare function home realm. Shared ToPropertyKey no longer leaks the compact internal Int index representation to a semantic caller; it yields spec String or Symbol after resumable guest ToPrimitive.

## Architectural scope
New VM realm records in src/vm/realms.rs own separate global objects, intrinsic constructor/prototype identities, canonical native error prototypes, and moving-GC roots/remaps in the existing SINGLE semantic VM heap. No extra heap and no fabricated RegExp.prototype. The JX-owned native $262.createRealm method is seeded by the existing bytecode compiler, not implemented by a JS test mock.

New src/vm/semantic_property.rs gives semantic slow-path callers a single Rust property ABI for OrdinaryGet, OrdinarySet, GetOwnProperty, DefineOwnProperty, Delete, HasProperty, GetPrototypeOf, SetPrototypeOf, plus spec-visible ToPropertyKey. Existing Reflect/descriptor/Proxy/getter/setter and guest-call continuation algorithms are reused; native physical storage does not add competing semantic dispatch.

Agent 1 retains physical GcHeap ownership migration. Current live VM semantic ObjectRef is not proof that physical GcHeap cutover is complete. Agent 3 retains guest bytecode call frames, home realm for guest closures, exact-PC continuation and native-to-VM transfers. Foreign native callbacks requiring a parked guest frame fail closed; crossrealm evalScript does not yet execute foreign realm guest bytecode and also fails closed. Ordinary guest accessors installed on foreign objects are verified with correct callbacks/receiver/error identity, but general guest function [[Realm]] activation is **not certified**.

## Performance
An alternating 3-trial per-engine process-level diagnostic of 300,000 primitive relational iterations yielded identical checksum 502100:
- Accepted Round54 pinned executable: median **4.36453 seconds** (SHA 5a39496d3713e454dfb0e5a60138699dccde9a6d5de2d7a652bb7c279763099f).
- Final Round55 pinned executable: median **4.37476 seconds** (SHA 415ee2ee737ea351f49b4bb88dab3741dbca4db09ba05cfaac7569a66a33fbcb).
- Difference **+0.01023 seconds, ~0.23%**, not meaningful on a loaded VPS; no proven performance parity or regression. Results in primitive-perf.tsv and primitive-perf.json.

## Explicit production integration blocker
The shared live checkout's production Cargo build is blocked by **six E0277 Send trait errors** in other-agent-owned reference interpreter run_program scoped threading and AST ShadowRealm realm_request scoped threading, involving raw native GC pointers and braun module pointers. Agent2 did not overwrite those files or introduce unsafe Send implementations. The isolated reference-only compile shims are excluded from the live tree and VM-only execution. The final CLI is therefore **a verified isolated VM-only binary**, not a certified integrated all-agent production binary.

The 15-family migration ledger remains PARTIAL in reports/agent2-round55-migration-ledger.json. No claim of full Test262, complete foreign script execution, complete native GcHeap ownership, or JX-Metal ABI certification.

## Locations
- reports/agent2-round55-final.md — this verified final report
- reports/agent2-round55-ledger.md — chronological evidence and blockers
- reports/agent2-round55-migration-ledger.json — 15-family update
- reports/agent2-round55-source-sha256.json — exact live/isolated source parity
- reports/agent2_round55_crossrealm_campaign.py and reports/agent2_round55_regexp_full_campaign.py — original strict Test262 campaigns using native JX host
- /mnt/sharedata/cargo-target/agent2-round55/after-home-instanceof — frozen binary/library, strict results, Rust results, Node differentials and benchmark logs
