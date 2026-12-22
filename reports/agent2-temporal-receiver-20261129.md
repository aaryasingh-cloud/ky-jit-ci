# Agent 2 — Temporal prototype receiver regression, 2026-11-29

## Reproduced
The canonical "round-function-proto" checkpoint passed 1,254/1,314. "round-zoned" passed 1,174/1,314: 38 gains and 118 losses. Materialized prototype methods in "round-temporal-proto-fix" passed 718/1,314 because the stored unbound native methods still received a null receiver.

Root cause: Object.prototype shadows virtual Temporal toString/valueOf methods after enabling its prototype chain. Materializing Temporal methods as genuine own prototype properties preserves visibility but requires dynamic this for ordinary guest calls, not the stored BuiltinMethod receiver.

## Source repair
- src/vm/ops_classes.rs materializes prototype own methods from runtime::temporal::prototype_fields and retains ordinary descriptors, identity and mutation.
- src/vm/interpreter.rs routes actual guest this through call_function_value and CallMethodSpread for Temporal prototype methods selected by runtime::temporal::prototype_field_kind(kind,name)==Some(false). Static factories are deliberately excluded. No interpreter fallback.
- tests/agent2_temporal_method_shadow.rs contains two new regression tests: descriptors/overrides and detached call/apply/Reflect.apply brand validation.
- Two standalone VM-only probes: temporal-method-shadow-guard.js and temporal-unbound-call.js.

## Evidence
Failed intermediates are frozen in /mnt/sharedata/cargo-target/agent2-agent4-production-20261129/round-zoned and round-temporal-proto-fix.
Pre-edit source and exact hashes are in round-temporal-receiver/interpreter.before.rs and *.sha256. Build and strict replay run in the established shared Cargo target without deletion.
Verification pending: do not credit the repair until the exact 1,314 cases finish with zero prior-pass losses and zero unverified.
Agent 3 owns class/super/newTarget and relational ToPrimitive continuations. Agent 1 owns canonical object/GC slot identity.