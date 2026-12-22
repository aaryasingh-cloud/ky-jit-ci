# KY-JIT coordinator live resume — 2026-12-17 13:03 UTC

## Environment / preservation
- Active AWS checkout: `/home/ubuntu/projects/ky-jit`, HEAD `4daf82b` (2026-12-10), shared dirty working tree; do not reset, stash, or stage unrelated changes.
- Two preexisting OpenCode agent sessions and ongoing Cargo test invocations at inspection; source ownership not yet confirmed. Maximum three concurrent editing agents under controlling coordinator handoff; do not spawn more until ownership handshake.
- Root filesystem 619G total, 440G free at inspection.
- This report only added by coordinator; no production source edits, commits, or merges executed in this session.

## Direct reproduced evidence
- Existing executable: `/mnt/kyvelix-builds/kyjit-perf-20261217/release/jx` (dated Dec 17).
- Repro `/tmp/jx_coordinator_ascii_20261217.js`: `'x'.repeat(65536)`, sum of `charCodeAt(i)` across all 65,536 positions, checksum 7,864,320.
- JX VM 2875ms, hybrid (VM fallback) 2828ms, Node V8 3ms using Date.now, single unpinned runs. These are smoke comparisons, not controlled benchmark gate; require repetitions, CPU pinning, V8 --jitless separately, isolation and paired wall measurements.
- Code evidence: `src/vm/ops_strings.rs` `ascii_unit_byte` invokes `s.is_ascii()` per lookup; `vm_string_char_code_at` also invokes it, so indexed ASCII scans are O(n^2) over repeated reads for a long string.
- `super.m(change())` smoke case: VM 3, hybrid 3 (hybrid declined native and executed VM), Node v22.24.0 3. Does not certify Tier-1 native path. Dedicated `tests/astra_super_order_regression.rs` should be run as soon as build lock releases.
- Latest `reports/t262_verify/regression_last_results.txt`: 1,091 PASS scenario lines, five intact kernel checksum lines. This is not a full strict Test262 score.
- Strict Test262 full baseline is from Nov 25 (95,225/104,193 verified), cannot be compared directly to later legacy-harness percentages.

## Coordination priority and ownership protocol
1. Agent A / strings: reserve `src/vm/ops_strings.rs` plus narrow representation/helper scope AFTER verifying existing owner. Replace repeated full-string ASCII inspection by an O(1) admissible ASCII/Latin1 representation or defensible cache; Unicode/surrogate correctness must remain exact. Bench before/after long and short strings + targeted string tests, Node parity, allocations, RSS. Do not simply `get_unchecked` against unproved ASCII.
2. Agent B / Tier-1: isolate method-call/native-entry fallback and lexical ABI, with named function ownership in `src/backend/baseline/*` only after existing owner release. Must pass real Richards, `super` timing, prototype mutations, exceptions and moving-GC; report VM transfers/cycles and end-to-end cold/warm timing.
3. Agent C / correctness: independent strict Test262 failure triage and targeted fixtures, no production files shared with A/B; check full audit preconditions and compile failure clusters. Do not claim global percentages without full frozen assessor execution.
- Do not launch additional writing agents until preexisting agents' identities and leases are confirmed; current code ownership is unknown.
- Gate each change with changed-file diff, full targeted tests, kernel checksums, CPU-pinned matched A/B, regression accounting and commit hash; leave unrelated edits untouched.
