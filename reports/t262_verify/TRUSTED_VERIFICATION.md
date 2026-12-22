# Fail-closed Test262 verification
Use trusted_verify.py on a frozen binary and a frozen Test262 checkout. Do not
treat an unverified outcome as a pass or equate a legacy score with this audit.
The runner records original source, assembled test, include header and witness
hashes; verifies a separate original run and instrumented execution; validates
exact async completion plus the instrumented callback; rejects timeout,
signal, unexpected exit and internal verifier failures; and separately checks
parse-negative and runtime-negative behavior. A runtime negative must also
demonstrate entry into the test body. Raw positives are not modified and are
unverified without an execution witness. The current JX CLI does not expose an
authoritative module linking phase or unhandled-promise rejection reporting;
module negative phases and suspected asynchronous effects in synchronous tests
are therefore not certified. This is conservative evidence, not a proof that
every assertion of every test is semantically correct. Instrumentation
disagreements are unverified, not automatically failures. Host functions not
supported by the adapter cannot earn credit through a synthetic exception.
The independent source_audit.js uses the installed Test262 stream builder and
checks original byte preservation and exact scenario IDs. Compare its ledger
with the independent verifier's results. Keep both runner and binary hashes.
The current live legacy harness is unchanged because active campaigns use it.
