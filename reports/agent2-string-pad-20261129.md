# Agent 2 — canonical StringPad migration and production integration checkpoint

Date: 2026-11-29. Owner Agent 2. Status: compiled JX-VM verified, Metal callback ABI not certified.

## Mandatory architecture and migration reading
Complete FINAL(2).md (1028 lines, especially 0, 3.3, 4, 13, 16, 18, 19) was read from the Project file catalog; repository AGENTS.md, dataset BASELINE.md, dataset WORKTRACK.md, Agent 4 FINAL_HANDOFF.md and production-migration-ledger.md were inspected. The reference UTF-16 adapter and current runtime, VM dispatch, string built-ins, value/GC root, and reflection continuations were inspected. No cumulative Agent 4 patch was blindly applied.

## Verified immutable Test262 evidence
- Before binary SHA-256: 1405b71656b73c6141e06d12ce6c43e5382b8a9d29fa8614d2cba17182f861d3
- After binary SHA-256: ab9a3b9f783ef2d5ca166200857cea036a16d77582596314d03d1f685c010c0f
- String.prototype.padStart/padEnd: before 8/52 pass, after **52/52 pass**, +44 actual passes, 0 failed, 0 unverified, 0 prior pass losses.
- String.prototype trim/trimStart/trimEnd: 350/350 pass, zero losses.
- RegExp.prototype getter/toString cohort: 256/274 pass, 0 fail, 18 unverified due unsupported cross-realm host API, zero losses.
- Frozen Agent 4 canonical production gate: 1296/1314 pass, 18 unchanged Temporal.Instant failures, 0 unverified, 1296 pass-to-pass, 18 fail-to-fail, zero prior-pass loss. Agent4's 1314/1314 *preview* must not be claimed as published live.
- Strict VM-only tier controls: 8/8. Exact scenario IDs, source hashes, harness bytes, and binary hashes matched between runs. No AST execution fallback.
- Node/V8 differential on 1024 deterministic UTF-16 samples times two padding methods: **2048/2048 exact UTF-16 output arrays matched**; 0 mismatch. Includes lone surrogates, random code units, partial astral padding, and empty fillers. This is correctness validation, not a benchmark.
- **Compiled Rust integration: 11/11 passed, 0 failed.** All 5 integration test files were compiled independently by rustc --test and linked against the actual compiled production jx_ir rlib from the successful Cargo build: 3 StringPad + 4 StringTrim + 1 RegExpToString + 2 Temporal dynamic receiver + 1 Temporal prototype descriptor. Every compiled test binary exited 0. Per-file compiler/link and test run evidence: pad-evidence/after/agent2_*-direct-{rustc,run}.log and pad-direct-run.log. Cargo test command was blocked on an unrelated active shared target lock and was stopped to avoid redundant build contention; do not represent this as a successful Cargo-test invocation.
- The 3 exact JS sources embedded in tests/agent2_string_pad.rs were also extracted to stand-alone frozen JS files and each executed successfully on pinned --tier=vm-only binary with explicit JX-TIER-ENTER/JX-TIER: vm and exit 0; this supplements (does not substitute for) Cargo test compilation. Sources: pad-evidence/after/pad-rust-source-probe-{1,2,3}.js.
- Independent compiled Rust extraction of the exact shared pad_units source and its existing unit test: 1/1 passed, zero failed; stand-alone source and test executable at pad-evidence/after/pad-shared-core-isolated{.rs,-tests}. This is a helper-level test, NOT the full Cargo integration result.

## Canonical semantic source and new API
Shared function: src/runtime/string.rs: pad_units(source:&[u16],target:usize,fill:&[u16],start:bool) -> Result<Vec<u16>,String>. Backend-neutral, lossless UTF-16. Allocates output once with checked reservation; unchanged runtime resource ceiling 536870911 units; never calls guest code or keeps GC references. Returns RangeError string on allocation/cap failures. Reference interpreter/utf16_string.rs delegates *the same padding algorithm* to this helper; source conversion remains in reference adapter. JX-VM vm_string_pad_units also delegates the same algorithm.

VM observable steps: RequireObjectCoercible and receiver ToString; target ToLength via number-hint guest ToPrimitive when needed; if max does not exceed string length, return without touching fill; otherwise ToString(fill) (default space for undefined); shared StringPad. Each guest conversion is a rooted ReflectContinuation::StringPad state with phase number, visited and remapped across moving GC. Existing TemplateToString and numeric-hint callback protocols used; completed guest effect never replayed. Preserve direct primitive fast path and dynamic this for detached call/apply/Reflect.apply. String.prototype own method descriptors, function identity, arity=1.

New source paths: src/runtime/string.rs, src/reference/interpreter/utf16_string.rs, src/vm/ops_strings.rs, src/vm/ops_async.rs, src/vm/ops_classes.rs, src/vm/ops_objects.rs, src/vm/interpreter.rs, tests/agent2_string_pad.rs. Campaign reports/agent2_string_pad_campaign.py. Source diff check passed. No dependencies added, no second VM, GC, AST path or permanent IR.

## Module migration matrix
| Family | Shared source/authority | Classification and remaining ownership |
|---|---|---|
| Math / Number | runtime/math.rs; runtime/number.rs | Partial canonical pure helpers; object coercion and full coverage require RuntimeContext |
| BigInt | runtime/bigint.rs | Partial pure arithmetic; ToNumeric conversions and object wrappers need resumable guest calls |
| String / UTF-16 | runtime/string.rs; reference utf16_string.rs | **Verified shared pad/trim slices**; remaining methods require canonical extraction and callback handling |
| RegExp / protocols | runtime/regexp.rs; runtime/regexp_protocol.rs | Partial canonical source/flags/exec; 18 unverified cross-realm; custom exec and symbol protocols need guest callbacks |
| Temporal | runtime/temporal.rs; temporal_now.rs | Partially integrated; 18 remaining Temporal.Instant failures, class/newTarget/operator coercions Agent3 |
| Intl | runtime/intl.rs; intl_datetime.rs | Partially shared pure locale/date computations; options and callbacks not full |
| Date | runtime/date.rs; intl_datetime.rs | Partially shared; complete coercions and all Date Test262 not certified |
| JSON | runtime/string.rs json quoting; interpreter/VM JSON paths | Pure quote helpers shared; replacer/toJSON/getters require suspendable guest calls |
| Arrays / splice | runtime/collections.rs; reference array_protocols.rs; vm ops_arrays.rs | Partial splice helper; species/holes/proxies/observable length need full RuntimeContext |
| TypedArrays / DataView | runtime/buffer.rs, VM adapters | Partial shared backing/index primitives; detach/resize/guest callbacks incomplete |
| ArrayBuffer / SharedArrayBuffer | runtime/buffer.rs | Shared buffer algorithms partially implemented; native stable backing and atomics pending |
| Map / Set / weak | runtime/collections.rs, VM built-ins | Partial migration; identity, ephemeron GC, iterator callbacks pending |
| Object / Reflect / Proxy | runtime/object.rs; runtime/value.rs; VM reflect | Partial; Agent1 canonical descriptors/heap and Agent3 guest traps required |
| Promise-related | VM Promise/continuations | Existing VM support; shared generic ABI and native resumability pending Agent3 |
| Annex B | runtime/annex_b_strings.rs | Shared pure HTML/escape helpers; complete realm/prototype coverage pending |
| Interpreter-only | reference/interpreter.rs | AST executor is not eligible for migration as VM fallback |
| Remaining unsupported | cross-realm/Temporal | Explicitly unverified, no pass credit; Agent1/3/5 dependencies |

## Native ABI / GC / effect contract
Pure pad_units takes borrowed exact UTF-16 slices and owns a Vec result. The Metal adapter must first run observable conversions with the canonical guest ABI, root/copy/pin values across safepoints, retain exact completion/exception, define the native-to-generic effect phase, and materialize the returned String through canonical JXValue. Raw pointers to movable GC buffers cannot persist across safepoints. This new pure Rust entry point alone does NOT prove a Metal helper-call ABI. No new native stack map, native callback, native continuations or optimized-metal execution was certified.

## Performance and pending integration
No speedup claimed. New primitive path uses one checked output allocation and UTF-16 slice copies; benchmarking of throughput, allocations, RSS, p99, complete engine, and Node speed remains **not measured**. No dependency upgrades or artifact deletion. Agent1 owns canonical RuntimeContext and native roots; Agent3 owns general guest calls/newTarget/realm host API; Agent5 owns full Test262 and release/benchmark gates. Production source is modified and selected compiled VM scopes verified; full ECMAScript and Metal compatibility are NOT yet complete.

## Preliminary VM-only and Node runtime diagnostics — not a performance admission gate
Three serial process-level executions on the same VPS, 30,000 iterations each per sample (includes CLI process startup, parsing, and VM execution; Node JIT not controlled). Timings recorded using /usr/bin/time and complete per-trial checksums under pad-evidence/after/diagnostic-bench.txt. No per-operation allocation instrumentation, native Metal or optimized production release test was performed.

| Workload | Median wall time (seconds) | Peak RSS samples (KiB) | Checksum each trial |
|---|---:|---|---:|
| Frozen old JX-VM String.trim | 0.32 | 64256, 64512, 64512 | 90000 |
| New JX-VM String.trim | 0.28 | 13440, 14080, 14080 | 90000 |
| New JX-VM String.padStart/padEnd | 0.48 | 14080, 13952, 13824 | 3960000 |
| Node.js V8 String.padStart/padEnd | 0.04 | 52420, 52352, 52340 | 3960000 |

This is a rough launch+execution diagnostic and does not isolate the semantic change or prove a speedup. The pre/post trim binaries also contain concurrent unrelated source changes; therefore timing and RSS differences cannot be attributed to StringPad migration. Node is faster on this workload; the engine is deliberately forced VM-only, so the result is not an AOT performance comparison.

## Evidence paths on VPS
- Frozen new binary: /mnt/sharedata/cargo-target/agent2-agent4-production-20261129/pad-evidence/after/jx
- New 52 Test262 scope: pad-evidence/{before,after/pad52}
- Prior frozen cohorts replayed: pad-evidence/after/{trim350,regexp274,strict1314}
- Rust build: pad-evidence/build-pad-retry.log
- Compiled Rust integration artifacts: pad-evidence/after/{pad-direct-rustc.log,pad-direct-run.log,agent2_*-direct-rustc.log,agent2_*-direct-run.log}.
- Shared helper source snapshot hashes: pad-evidence/after/post-build-source-sha256.json (current checkout snapshot, not an immutable whole-tree provenance proof).
- Node differential: pad-evidence/after/pad-1024-differential.js, pad-1024-inputs.json, pad-1024-node.json, pad-1024-jx.json, pad-1024-jx.stderr
- Rust integration: pad-evidence/after/integration-tests.log
- Derived original 1314 exact-ID baseline input: pad-evidence/after/frozen1314-input.json SHA-256 bb44b6f0c69c03addd97889c94c0f2760de7e9c1942f64d512d10965069c603f
