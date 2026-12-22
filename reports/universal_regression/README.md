# Universal JX regression matrix — revision 1

This is a **conservative portable regression lane**, not an implementation of
every vendor's full native test driver. The upstream files remain unchanged.
The manifest distinguishes eligible tests, deferred tests and sampled tests.
Never use file inventory counts as executed test counts.

## Engines and tiers

Nine executable reference configurations: d8, Node 26, Node 22, JSC, Bun,
SpiderMonkey, QuickJS-ng, original QuickJS and Hermes. Families, not aliases,
count toward independent agreement (V8, JSC, SpiderMonkey, QuickJS, Hermes).

Three separate JX lanes:

* Native reference audit: revision-2 evidence file, phase, completion,
  actual captured assertion closure entries, unsupported host calls,
  pending jobs and rejected promises. No stdout-only pass.
* Forced bytecode VM: JX_FORCE_VM=1 plus exactly one JX-TIER: vm trace.
* Normal optimized dispatch: exactly one JX-TIER: compiled trace.
  A fallback never earns optimized-tier credit.

The CLI traces are whole-program dispatch evidence, not complete native
per-function JIT instrumentation. CLI results are observational. A missing
tier trace is unverified, including runtime errors without a tier tag.

## Suite contracts

V8 mjsunit uses the original mjsunit.js helper; selected actual assertion
closures are aliased into the existing native audit's identity capture
fields without wrapping them. Aliasing adds global names and thus is an
adaptation, not proof of identical global-observation semantics.
V8 WebKit uses the original standalone pre/post scripts and expected text.
SpiderMonkey portable cases use SameValue assertEq and the instanceof
assertion subset, without pretending to implement JIT or GC intrinsics.
JSC self-checking scripts retain throws; JSC shell-only directives defer.
QuickJS retains the original self-checks, including the explicitly optional
missing test_assert.js loader; no fake loaders.
Hermes/Static Hermes only literal full-line CHECK and CHECK-NEXT contracts
are supported. Compiler IR, regex FileCheck, custom flags and dependencies
defer. Hermes 0.13 is an older reference; it may not support newer features.
The official Test262 portable lane retains metadata, original scenario
enumeration and separate includes for positive synchronous scenarios.
Run test262-native.sh for the authoritative full native suite, including
modules, negatives and async. Do not combine the two denominators.

Library, compiler, WPT, Node/Bun/Deno host suites and benchmark sources
are inventoried but deferred until their actual upstream runner and host
contracts are implemented. Fuzzing generators are separate campaigns.

## Verdict policy

At least two distinct successful reference families must agree on output;
contradictory successful outputs leave the oracle unresolved. A failed
reference engine may lack a feature. Raw failures are not automatically
spec defects. Native structured success plus independent agreement and
captured assertion evidence or explicit expected-output contract can
receive corroborated_pass. With no assertion count it is observed_pass.
A known independent output mismatch is fail. Missing coverage or host
support is unverified. A separate combined-source oracle must validate the
CLI test variant before running VM and optimized paths. Strict scripts
with separate helpers are not concatenated. CLI completion markers are
observations only, not trustworthy in-engine assertion counters. Use
tier_probes.py for actual calculated-value comparisons rather than a fixed
completion sentinel.

Each run pins engine executables and payloads, harness and binary hashes;
per-case records include source, helper, expected output, generated tier
source hashes, raw stdout/stderr, timing, exit status, evidence and actual
tier traces. Results are JSONL; summary is atomic. No automatic score
promotion based on another engine's pass. Native assertion counts count
entries, not a proof of all assertions returning correctly. A nonce output
witness is not a security boundary or proof that every statement executed.

## Running

    python3 runner.py --out /mnt/temp/new-matrix --workers 4 --timeout 15 \
        --suite v8-mjsunit --suite v8-webkit --suite sm-jit --suite sm-jstests \
        --suite jsc-stress --suite quickjs --suite hermes --suite static-hermes

Use --limit-per-suite 3 for a pilot; --controls-only for admission tests;
--inventory-only to inventory without running; --suite test262 for the
portable positive cross-engine lane; --binary and --native to pin new
release candidates. The default is the last fully audited frozen release.
All run outputs must be new directories. The trusted official full native
runner can be invoked with test262-native.sh BINARY OUTPUT --workers 8
--timeout 45. That is a separate runner with its own execution policy.

The portable matrix runs each guest as nobody, with no network namespace
access, scrubbed environment, per-case scratch, bounded output, CPU and
wall-time limits. It is not a complete filesystem/security sandbox; use
only trusted upstream corpora and run within a memory-limited systemd
service. No frequency changes, global installs or live engine changes.

## Known gaps

No universally correct oracle exists. Regex-based conservative admission
can defer valid tests or miss a host requirement; such a case is not
automatically certified. No fake host functions, no dropped vendor flags,
no unsupported-module or async passes. Explicit typed negative handling
for non-Test262 vendor suites, comprehensive GC/JIT intrinsics, native
VM/compiled assertion instrumentation, and full library/runtime/benchmark
drivers remain future integration work. Current tier_probes evidence
distinguishes incorrect CLI completion value from correct explicit print
results. Do not interpret a CLI completion defect as eight arithmetic
failures.
