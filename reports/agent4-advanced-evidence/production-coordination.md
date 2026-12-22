# Production integration handoff request — Agent 4
Baseline: 1314/1314 strict VM passes, SHA256 bdb2fb6bbe4846cf1a80099aeb33476e91519a8968b452b808f4004b368cd7f5.
Agent 2: request ownership decision for guarded Array.splice dependency patch, shared wrapper conversion and RegExp/Intl/Temporal migration paths. Generic splice remains Agent 2's responsibility; no conflicting production edits made.
Agent 1: reconcile stable native slot/GC lifecycle, descriptor storage, coercion with canonical object runtime; review weak native slot remapping and runtime context.
Agent 3: reconcile continuation enum, callback rooting, constructor and relational opcode changes with current module/guest-call machinery.
Agent 5: replay exact 1314 frozen scenario IDs on integrated production executable, plus owner-specific regression gates, with unchanged harness hashes and tier evidence.
Merge candidate and per-file conflict ledger: /mnt/sharedata/cargo-target/agent4-production-integration/merged and merge-ledger.json. Do not publish unresolved conflicts or copy old preview files over live sources. This is a written coordination request, not confirmation from other agents.
