# Native Test262 evidence revision 2

Scope: JX reference interpreter, not VM/JIT. No guest output can confer pass.
The official doneprintHandle.js helper is captured by closure identity before
later includes execute. Count genuine completion/failure calls, never print
markers. Missing helper identity is unresolved. Error-object shape evidence
additionally requires the matching intrinsic prototype. String errors and
uncertain constructor identity remain unresolved. Infrastructure faults are
unverified, not semantic failures. The independent supervisor checks typed
counters, phase invariants, duplicate JSON keys, full scenario enumeration,
source/helper hashes, binary and suite hashes. It does not use another engine
to fabricate native execution outcomes.

Run revision-2 supervisor and controls with the dedicated audit binary built
using `cargo build --release --features test262-audit --bin jx-test262`.
The older supervisor stays available for frozen historical binaries. The
revision-2 supervisor rejects evidence without audit_revision=2.

Remaining limitations: parser errors originate from an untyped frontend
Result, so parser-negative evidence needs separate semantic review; resolution
and runtime errors lacking structured objects stay unverified; realm/agent/GC
host coverage is incomplete; no universal proof of execution correctness is
claimed. Assertion entry counts are diagnostics, not proof of assertion
coverage. VM/JIT require their own tier-specific evidence and tests. The
independent modern V8 comparison corroborates or disputes verdicts without
changing them. See reconcile_v2.py.
