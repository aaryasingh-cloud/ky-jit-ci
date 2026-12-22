# Strict VM-only Test262 host bridge

`jx-eshost-agent.js` is the canonical `eshost` ConsoleAgent for JX. **Use this file when rebuilding the Test262 harness**. The host runtime preserves JX's `$262.agent`, `$262.createRealm`, and `$262.detachArrayBuffer` hooks instead of replacing them with throwing stubs; it does not fall back to a reference interpreter.

To (re)install into the standard harness after `npm install`, run:

```bash
./scripts/test262/install-jx-eshost-agent.sh
```

Or pass the absolute path of another existing `node_modules/eshost/lib/agents/jx.js`. The installer backs up any different agent before replacement and checks JavaScript syntax. It never deletes unrelated files.

For regression testing use a strict VM-only JX executable wrapper (`jx --tier=vm-only ...`), the official `test262-harness --host-type jx`, and the real Test262 harness includes. A passing targeted inventory does not replace an independent full-suite sign-off.

Round 2's frozen 406-recovery evidence and original source snapshots are in `/mnt/sharedata/worktrack/jx-test262-r2-20261207/`; the live-main integration checkpoint is in `/mnt/sharedata/worktrack/jx-round2-main-integration-20261208/`.

Direct regression checks for the Round 1 native constructor metadata and Round 2 realm/species repairs are retained under `regressions/`. Run `./scripts/test262/run-strict-regressions.sh /absolute/path/to/jx` (each file is a separate strict VM-only process). The larger 563 + 1,060 + 282 scenario manifests and the full-scope comparison logs remain in the dated evidence directory; no AST fallback is permitted.

The optional `jx-eshost-dependencies.js` replacement fixes eshost's dependency collection for `import.defer()` and `import.source()` module references. The Round 3 isolated A/B recovered 2 strict VM-only Test262 scenarios out of 96 import-defer scenarios, with zero regressions, and preserved 32/32 known-passing module controls. Install into a specific eshost harness by running `./scripts/test262/install-jx-eshost-dependencies.sh /absolute/path/to/node_modules/eshost/lib/dependencies.js` after its currently active test campaign ends; the installer creates a timestamped backup. Do not change dependency scanners during a frozen signoff.

Round 3 additionally restores the VM-native `$262.IsHTMLDDA` hook in `jx-eshost-agent.js`. The isolated A/B on 27 previously failing Annex B source files (54 default/strict scenarios) recovered **30 passes / zero regressions** on the exact same Round 2 JX binary, with another **2 recovered import.defer scenarios** from the dependency scanner. Combined host changes preserved **1,060/1,060** previously passing controls and **282/282** species controls; the module scanner separately preserved 32/32 known-passing module scenarios. These are host-fidelity recoveries, not JavaScript engine fixes.
