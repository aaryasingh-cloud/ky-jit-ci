# Universal regression revision 2
Extends revision 1 without replacing the live engine or active audit jobs.

* vendor.py: native-reference lane for V8 mjsunit (original Flags and Files),
  SpiderMonkey (upstream JitTest.from_file, command, copy_variants and
  check_output), JSC (actual shell globals and explicit supported directives),
  Hermes / Static Hermes runtime (actual runtime and HBC emission/replay,
  LLVM FileCheck-18), QuickJS (original Makefile commands and staged relative
  test tree). Native flags must pass an engine-specific allowlist. Unknown
  options, unsupported policies, unimplemented variants and missing
  dependencies are unresolved, not JX passes. JSC is a single native variant,
  not the full Ruby runner. Hermes installed version is not Static Hermes;
  native runtime results on that corpus do not certify its compiler.
* phase_matrix.py: official Test262 phase-sensitive async, negative and module
  tests, revision-2 JX native audit plus a separate Node 26 VM reference.
  Actual captured done helper calls, duplicate and missing completion,
  exception prototype and native Error evidence, assertion entry/return/
  throw counters, rejection checkpoints, separate scripts, exact module
  phase, read-only fixtures. No fake realm, GC, agent or dynamic-import
  capabilities. Unsupported cases are unresolved. No VM/compiled credit
  without native phase evidence.
* portable_dependencies.py: extra JX cross-engine lane for validated upstream
  Files/include metadata without required vendor-specific flags. Original
  source and dependencies retained. Separate result from native-only lane.
* sandbox.py: local Bubblewrap, read-only public corpora and engine
  executables, private scratch, no network, PID namespace, unprivileged UID,
  time/output caps, stdout/stderr SHA-256 and invalid UTF-8 rejection.
  Jobs also need systemd cgroup memory and CPU limits.
* controls.py: adversarial isolation and supervisor checks.

Source file and dependency hashes, argv, phase evidence, output and exit
status are recorded. The phase runner compares independent records and
does not promote JX failures from a reference pass. Native vendor successful
exits are only native_observed_pass. Some upstream shells have intentional
debug stubs, and native suite exit status alone is not assertion evidence.
The Node VM is not a hostile-code security boundary; Bubblewrap protects
the host, but guest code and adapter share a process. No guarantee of
universally correct results or complete native instrumentation is claimed.

Current unresolved work: actual JX GC, independent realms, IsHTMLDDA, vendor
optimization intrinsics, complete timer/host and dynamic-import protocols,
native VM and optimized-tier assertion evidence, full V8 status/variant
driver, full JSC Ruby mode matrix, unimplemented lit pipelines, package
build and runtime/browser host runners. Never introduce no-op shell
functions to manufacture passes. Tests requiring these are not certified.
