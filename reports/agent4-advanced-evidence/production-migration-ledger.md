# Agent 4 migration ledger — reconciled candidate, not live publication

Frozen reference regression: 1,314 exact scenario IDs, SHA256 bdb2fb6bbe4846cf1a80099aeb33476e91519a8968b452b808f4004b368cd7f5.
Reconciled production-source candidate SHA256 e68f2ebfda44f884b71af04c0b2313656a3e136ed865eeef6f9805a4a8b358b8.
Candidate patch: production_reconciled_candidate.patch; per-file hashes and original conflicts: production-merge-ledger.json.

| Family | Reference algorithm source | Shared runtime destination / entry | VM adapter |
|---|---|---|---|
| Temporal.Now | src/reference/interpreter.rs | src/runtime/temporal_now.rs: NowMethod, evaluate_at, evaluate_value | src/vm/ops_async.rs, interpreter.rs |
| Temporal Instant formatting | src/reference/interpreter/temporal_prepare.rs | src/runtime/temporal.rs: InstantFormat | src/vm/ops_async.rs: InstantFormatState |
| Temporal Instant rounding, difference | src/reference/interpreter/temporal_prepare.rs | src/runtime/temporal.rs: InstantRound, PreparedDifference | src/vm/ops_async.rs: InstantRoundState, InstantDifferenceState |
| Temporal Duration field conversion | src/reference/interpreter/temporal_prepare.rs | src/runtime/temporal.rs: DURATION_FIELD_ORDER, duration_field_integer, NativeTemporal | src/vm/ops_async.rs: DurationReadState |
| Native Temporal constructor and slots | src/reference/interpreter.rs; src/runtime/temporal.rs | existing construct_native, NativeTemporal | src/vm/ops_async.rs; ops_classes.rs; ops_objects.rs; interpreter.rs; helpers.rs |
| RegExp flags, UTF16 iteration | src/reference/interpreter/regexp_getters.rs, regexp_symbol.rs | src/runtime/regexp_protocol.rs: FlagsGetter, flags_with, advance_string_index | VM callback adapter; remaining protocols pending |
| RegExp execution | src/reference/interpreter.rs | src/runtime/regexp.rs: Regex; regexp_protocol.rs: plan_utf16_exec, ExecPlan, ExecScratch | src/vm/ops_async.rs: RegExpInput/Index/Write, match materialization; ops_classes.rs; helpers.rs |
| Intl date formatting | src/reference/interpreter/intl_datetime.rs | src/runtime/intl_datetime.rs: DateTimeOptions, input_ns, temporal_skeleton, format_temporal_parts, format_instant | src/vm/ops_async.rs: InstantLocaleList/Options |
| Gregorian day count | src/reference/interpreter.rs; src/vm/ops_classes.rs | src/runtime/intl_datetime.rs: days_from_civil | existing Date helpers |
| Array splice dependency | src/reference/interpreter/array_protocols.rs | src/runtime/collections.rs: splice_delete_count | src/vm/ops_arrays.rs: vm_array_splice_dense; Agent 2 ownership pending |
| Template conversion and relational callbacks | existing guest coercion and reference semantics | existing runtime/coercion.rs, primitive_to_number | src/lower/semantic_to_bytecode.rs; src/vm/ops_calls.rs; interpreter.rs; ops_async.rs |
| Intrinsic descriptors and wrapper conversion | canonical descriptors and existing wrapper value extraction | existing runtime/object.rs; runtime/value.rs | src/vm/ops_objects.rs, ops_classes.rs, ops_async.rs |

Architecture gate: pure runtime algorithms are callable from same-crate VM and Metal modules, but no verified JX-Metal adapter exists for these advanced guest callbacks. Native slot lifecycle, stable intrinsic identity, RuntimeContext and guest-call ABI remain coordinated integration work. Do not equate module visibility with Metal semantic support. No performance claims from opt-level=0 candidate.

Scope runner: assigned_semantic_scope_baseline.py, 11,897 source files / 23,789 scenarios, complete built-ins Temporal/RegExp/Date/String, ECMA-402 subtrees and relevant Annex B directories. The trusted verifier and tier certification remain unchanged; parse negatives are counted separately. Final campaign not completed.
