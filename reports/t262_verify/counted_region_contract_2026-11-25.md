# Counted-region trial (reference execution hot path)

Scope: non-reentrant, finite lexical numeric for-loops. This is a bounded
reference-executor optimization, not a change to the PC-SSA/VM/native ABI.
It does not claim to implement general native OSR.

Contract:
- The actual initialized induction binding must be a mutable, uncaptured
  lexical Number. Integral, finite start/bound, +/-1 update, and strict
  monotonic test prove the exact trip count (64..250000).
- The entire region is compiled before any guest-visible operation.
  Only supported numeric operations, proven local declarations, ordinary
  static data literals, and guarded native WeakMap.set / dense Array.push
  are admitted. No arbitrary callbacks, property writes, proxy access,
  computed keys, or environment accessors are admitted.
- Resolve external declarative bindings before entry; reject with/module
  cases, TDZ, closures, shadowing ambiguities, and unsupported syntax.
  Nothing in the admitted region can invoke user code or change these
  bindings or the guarded prototypes.
- Collection receiver/prototype and array append guards establish ordinary
  method identity and absence of indexed interception. Capacity arithmetic
  is checked; bounded reserve failures reject before executing the region.
- On any proof failure, the original interpreter executes from the loop
  entry after the already-executed initializer. No replay after effects.
  The same heap/object identities and WeakMap storage are used.
- Native array iterator results can be elided only when the captured next
  function is the actual intrinsic and IteratorValue is consumed internally.
  Direct next() still returns its full guest-visible result object.

Independent checks:
- tests/standalone/counted_loop_guard.js (Node oracle, modified methods,
  inherited setters, captures, TDZ and live iterator behavior).
- bench/tools/counted_region_differential.py (64 deterministic variants,
  Node comparison and same-engine disabled-region comparison; requires
  selected regions).
- bench/tools/weakmap_gate.py (unchanged benchmark, 2000 assertions/run,
  alternating Node/JX, median strictly below 7 ms and Node).
- Official targeted Test262 comparison uses frozen audit-1, unchanged suite
  and host adapter. The first region snapshot passed 4093/4230 versus
  4085/4230, +8 / 0 regressions, all five numerical checksums unchanged.

First release snapshot measured 15 ms median with concurrent host load;
phase diagnostic observed 8–9 ms total. This does not satisfy admission.
Follow-up snapshots are independently measured and audited; do not claim
the 7 ms gate until the unchanged benchmark passes.

Follow-up admission results (same unchanged benchmark):
- Counted + iterator snapshot: 6,105/6,238 versus 6,103/6,238;
  no regressions; 64/64 counted differential variants selected and matched.
- Borrowed own-data / lookup snapshot: 5,499/5,680 versus 5,491/5,680;
  no regressions; all five numerical checksums unchanged. Loaded-host
  11-run median JX 11 ms, Node 10 ms. Both pinned to logical CPU 0 at
  nice -20, 21-run medians JX 7 ms, Node 6 ms. Gate not admitted.
- Read region: compile against actual intrinsic array iterator and captured
  lexical bindings. Only ordinary own data and guarded WeakMap slots can
  be read; only numeric existing mutable lexical bindings can be written.
  Writes commit together on successful iteration. Guard failure or abrupt
  statement replays that iteration through the original evaluator and
  permanently drops the region, never replaying committed iterations.
  Getter and abrupt-replay fixtures compare against Node.
- Read-region release snapshot: unchanged 11-run benchmark median JX 5 ms,
  Node 8 ms; gate PASS. Independent 31-run CPU 0 / nice -20 comparison:
  JX 5 ms, Node 6 ms; all JX workload samples 4–6 ms; gate PASS.
  Both guard fixtures (enabled/disabled), 64 deterministic differential cases
  and 16 torture checks passed. Targeted Test262 comparison in progress at
  admission; no claim of full-suite certification. Artifacts under
  /mnt/temp/jx-weakmap-read-region-20261125/.
